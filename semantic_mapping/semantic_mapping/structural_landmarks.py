"""O4.1: independent one-sided structural planes and co-observed edges.

This review registry does not use an OBB center or require an OBB axis.
The existing trusted object association is only a semantic/ROI prior.
Measurements are fitted in the original LiDAR frame, never in fused points.
No result is a 3D point landmark, a pose factor, or feedback to SLAM.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from semantic_mapping.landmarks import LandmarkPolicy, independent, mask_returns, visible_return_indices, valid_scan_context
from semantic_mapping.oriented_boxes import ObbPolicy, object_normals
from semantic_mapping.persistent_obb import ObbContext
from semantic_mapping.types import ObjectStatus


VERSION=1


@dataclass(frozen=True)
class StructuralPolicy:
    # Distinct acquisition/viewpoint checks also use the shared O4 policy.
    min_revisit_gap_sec: float = 8.
    max_seeds: int = 64
    max_planes_per_capture: int = 3
    max_planes_per_object: int = 4
    max_objects: int = 32
    max_retained_anchors: int = 1024
    max_diagnostic_fits: int = 2
    min_plane_fraction: float = .20
    max_abs_normal_z: float = .55  # default vertical infrastructure, not road/ground
    max_witnesses: int = 64
    overlap_radius_m: float = .30
    min_overlap_fraction: float = .20
    min_shared_witnesses: int = 3
    max_match_angle_deg: float = 20.
    max_match_distance_m: float = .50
    max_normal_error_deg: float = 10.
    normal_uncertainty_floor_deg: float = 3.
    min_corner_angle_deg: float = 35.
    edge_gap_m: float = .30
    min_edge_overlap_m: float = .25
    max_edge_error_m: float = .30

    def __post_init__(self):
        if (any(not math.isfinite(v) for v in vars(self).values())
                or any(type(v) is not int for v in (self.max_seeds,self.max_planes_per_capture,
                    self.max_planes_per_object,self.max_objects,self.max_retained_anchors,self.max_diagnostic_fits,
                    self.max_witnesses,self.min_shared_witnesses))
                or not 8<=self.max_seeds<=128
                or not 1<=self.max_planes_per_capture<=self.max_planes_per_object<=8
                or not 1<=self.max_objects<=128 or not 64<=self.max_retained_anchors<=4096
                or not 0<=self.max_diagnostic_fits<=8
                or not 16<=self.max_witnesses<=128
                or not 2<=self.min_shared_witnesses<=self.max_witnesses
                or not 0<self.min_plane_fraction<=1 or not 0<self.max_abs_normal_z<=1
                or not 0<self.min_overlap_fraction<=1
                or not 0<self.max_normal_error_deg<=self.max_match_angle_deg<45
                or not 0<self.normal_uncertainty_floor_deg<=self.max_normal_error_deg
                or not 15<=self.min_corner_angle_deg<90
                or any(v<=0 for v in (self.min_revisit_gap_sec,self.overlap_radius_m,
                    self.max_match_distance_m,self.edge_gap_m,self.min_edge_overlap_m,self.max_edge_error_m))):
            raise ValueError("invalid structural review policy")


def vec(v):
    return tuple(float(x) for x in v)


def angle(a,b,*,unsigned=False):
    value=float(np.dot(a,b))
    return math.degrees(math.acos(np.clip(abs(value) if unsigned else value,-1.,1.)))


def _basis(n):
    # A deterministic orthonormal basis on the plane.
    n=np.asarray(n)
    u=np.eye(3)[int(np.argmin(np.abs(n)))]
    u=u-n*(u@n);u/=np.linalg.norm(u)
    return np.column_stack([u,np.cross(n,u)])


def _witnesses(points,n,limit):
    if len(points)<=limit:
        return points
    xy=points@_basis(n)
    order=np.lexsort((xy[:,1],xy[:,0]))
    # Preserve all tangent extrema, useful for measured corner adjacency.
    corners=[int(f(xy[:,j])) for j in range(2) for f in (np.argmin,np.argmax)]
    sampled=order[np.linspace(0,len(order)-1,limit-4,dtype=int)]
    return points[np.unique(np.r_[corners,sampled])]


@dataclass(frozen=True)
class PlaneSample:
    capture_id: int
    stamp_ns: int
    camera: str
    cloud_frame: str
    session: int
    graph_revision: int
    sensor_origin_world: tuple
    sensor_quaternion_world: tuple
    view_direction_world: tuple
    normal_local: tuple
    offset_local: float
    support_center_local: tuple
    witnesses_local: tuple
    normal_world: tuple
    support_center_world: tuple
    rms_m: float
    points: int
    patches: int
    motion_bound_m: float

    @property
    def rotation(self):
        return Rotation.from_quat(self.sensor_quaternion_world).as_matrix()

    @property
    def witnesses_world(self):
        return np.asarray(self.witnesses_local)@self.rotation.T+self.sensor_origin_world


def _fit_cov(points):
    mean=points.mean(axis=0)
    q=points-mean
    eig,basis=np.linalg.eigh(q.T@q/len(points))
    return mean,eig,basis[:,0]


def fit_planes(points,scan,capture_id,camera,context,policy=StructuralPolicy(),
               common=LandmarkPolicy(),normal_policy=ObbPolicy()):
    """Deterministic bounded normal/offset consensus in the source scan.

    Reliable C++ (or reference) normals guide seeds. Score at most 64
    actual return planes at a time and refit inliers; no random RANSAC,
    AABB axes, or prior world orientation enters the plane measurement.
    """
    p=np.ascontiguousarray(points,dtype=np.float64)
    if len(p)<common.min_face_points or len(p)>common.max_points:
        return []
    normals,reliable,_,_=object_normals(p,normal_policy)
    remaining=np.flatnonzero(reliable)
    cosine=math.cos(math.radians(common.normal_angle_deg))
    T=scan.T_world_from_cloud
    R,t=T[:3,:3],T[:3,3]
    quat=vec(Rotation.from_matrix(R).as_quat())
    results=[]
    while len(results)<policy.max_planes_per_capture and len(remaining)>=common.min_face_points:
        q=p[remaining];n=normals[remaining]
        seed=np.linspace(0,len(q)-1,min(len(q),policy.max_seeds),dtype=int)
        sn=n[seed]
        offsets=np.einsum("ij,ij->i",q[seed],sn)
        hits=(np.abs(n@sn.T)>=cosine)&(np.abs(q@sn.T-offsets)<=common.plane_band_m)
        scores=hits.sum(axis=0)
        selected=None
        # Try well-supported proposals; a line-like or ground proposal
        # cannot shadow another actual plane. Cost is bounded by seeds.
        for j in np.argsort(-scores,kind="stable"):
            if scores[j]<max(common.min_face_points,policy.min_plane_fraction*len(q)):
                break
            inds=np.flatnonzero(hits[:,j])
            mean,eig,normal=_fit_cov(q[inds])
            if eig[1]<=1e-6 or eig[0]>.1*max(float(eig.sum()),1e-12):
                continue
            # One measured-normal inlier refinement, then independent final fit.
            inds=np.flatnonzero((np.abs(n@normal)>=cosine)&
                               (np.abs((q-mean)@normal)<=common.plane_band_m))
            if len(inds)<max(common.min_face_points,policy.min_plane_fraction*len(q)):
                continue
            points_on=q[inds]
            mean,eig,normal=_fit_cov(points_on)
            if eig[1]<=1e-6 or eig[0]>.1*max(float(eig.sum()),1e-12):
                continue
            if np.count_nonzero(np.abs(n[inds]@normal)>=cosine)<common.min_plane_fraction*len(inds):
                continue
            length=np.linalg.norm(mean)
            if length<=1e-6:
                continue
            direction=-mean/length
            if normal@direction<0:
                normal=-normal
            nw=R@normal
            if normal@direction<common.min_incidence or abs(nw[2])>policy.max_abs_normal_z:
                continue
            tangent=(points_on-mean)@_basis(normal)
            if np.any(np.ptp(tangent,axis=0)<common.min_face_span_m):
                continue
            patches=len(np.unique(np.floor((tangent-tangent.min(axis=0))/common.face_patch_size_m),axis=0))
            if patches<common.min_face_patches:
                continue
            rms=float(np.sqrt(np.mean(((points_on-mean)@normal)**2)))
            if rms>common.plane_band_m:
                continue
            witness=_witnesses(points_on,normal,policy.max_witnesses)
            selected=(inds,PlaneSample(int(capture_id),int(scan.stamp_ns),camera,scan.frame,
                int(scan.session),context.graph_revision,vec(t),quat,vec(R@direction),vec(normal),
                float(normal@mean),vec(mean),tuple(vec(row) for row in witness),
                vec(nw),vec(R@mean+t),rms,int(len(inds)),int(patches),float(scan.motion_bound_m)))
            break
        if selected is None:
            break
        inds,measurement=selected
        results.append(measurement)
        # Every selected voxel belongs to at most one plane.
        remaining=np.delete(remaining,inds)
    return results


def patch_overlap(a,b,normal,policy):
    """Actual tangent witnesses must overlap, not merely share a plane."""
    a=np.asarray(a);b=np.asarray(b)
    if not len(a) or not len(b):
        return 0.
    B=_basis(normal)
    # Subtract a common origin for large-coordinate maps.
    x=(a-a[0])@B;y=(b-a[0])@B
    delta=x[:,None,:]-y[None,:,:]
    close=np.sum(delta*delta,axis=2)<=policy.overlap_radius_m**2
    na=int(np.count_nonzero(close.any(axis=1)));nb=int(np.count_nonzero(close.any(axis=0)))
    if min(na,nb)<policy.min_shared_witnesses:
        return 0.
    return min(na/len(a),nb/len(b))


@dataclass(frozen=True)
class PlaneReference:
    normal_world: tuple
    point_on_plane_world: tuple   # equation/patch anchor, NOT a centroid landmark
    offset_world: float
    witnesses_world: tuple
    capture_ids: tuple
    frozen_stamp_ns: int
    sigma_m: float
    sigma_angle_deg: float


@dataclass(frozen=True)
class PlaneHoldout:
    sample: PlaneSample
    distance_residual_m: float
    normal_residual_deg: float
    overlap_fraction: float
    measurement_sigma_m: float
    residual_sigma_m: float


def freeze_plane(samples,policy,common):
    if len(samples)<common.min_reference_views:
        return None
    n=np.mean([s.normal_world for s in samples],axis=0)
    norm=np.linalg.norm(n)
    if norm<.5:
        return None
    n/=norm
    normals=[angle(n,s.normal_world) for s in samples]
    centers=np.asarray([s.support_center_world for s in samples])
    # Offsets about a nearby anchor, not orientation-dependent global origin.
    center=centers[0]
    offsets=(centers-center)@n
    spread=float(np.ptp(offsets))
    sigma=common.uncertainty_floor_m+spread+max(s.rms_m for s in samples)
    if (max(normals)>policy.max_normal_error_deg or spread>common.max_face_spread_m
            or sigma>common.max_reference_sigma_m):
        return None
    anchor=centers.mean(axis=0)
    anchor+=n*(float(np.median(offsets))-(anchor-center)@n)
    witness=np.vstack([s.witnesses_world for s in samples])
    return PlaneReference(vec(n),vec(anchor),float(n@anchor),
        tuple(vec(row) for row in witness),tuple(sorted({s.capture_id for s in samples})),
        max(s.stamp_ns for s in samples),sigma,policy.normal_uncertainty_floor_deg+max(normals))


def compare_plane(sample,ref,policy,common):
    n=np.asarray(ref.normal_world)
    residual=float(n@(np.asarray(sample.support_center_world)-ref.point_on_plane_world))
    overlap=patch_overlap(sample.witnesses_world,ref.witnesses_world,n,policy)
    sigma=common.uncertainty_floor_m+sample.rms_m+ref.sigma_m
    return PlaneHoldout(sample,residual,angle(n,sample.normal_world),overlap,sigma,sigma+ref.sigma_m)


@dataclass
class PlaneTrack:
    plane_id: int
    samples: list = field(default_factory=list)
    reference: PlaneReference|None = None
    holdouts: list = field(default_factory=list)
    reason: str = "collecting_independent_views"
    revoked: bool = False

    def comparison(self,s,policy,common):
        if self.reference:
            h=compare_plane(s,self.reference,policy,common)
            return h.normal_residual_deg,abs(h.distance_residual_m),h.overlap_fraction
        a=self.samples[0]
        n=np.asarray(a.normal_world)
        return (angle(n,s.normal_world),abs(float(n@(np.asarray(s.support_center_world)-a.support_center_world))),
                patch_overlap(s.witnesses_world,a.witnesses_world,n,policy))

    def revoke(self,reason):
        self.revoked=True;self.reason=reason
        self.samples.clear();self.holdouts.clear();self.reference=None

    def ready(self,common):
        return self.reference is not None and len(self.holdouts)>=common.min_holdout_views

    def anchors(self):
        return {s.capture_id for s in self.samples}|{h.sample.capture_id for h in self.holdouts}

    def record(self,common,retained=False,compact=False):
        phase=("revoked" if self.revoked else "retained" if retained else
               "review_ready" if self.ready(common) else "reference_ready" if self.reference else "collecting")
        return {"plane_id":self.plane_id,"phase":phase,"reason":self.reason,
                "reference_type":"structural_plane","canonical_center_world":None,
                "reference":{k:v for k,v in vars(self.reference).items() if not compact or k!="witnesses_world"} if self.reference else None,
                "translation_observable_basis":[self.reference.normal_world] if self.ready(common) else [],
                "translation_nullspace_world":_basis(self.reference.normal_world).T.tolist() if self.ready(common) else [],
                "geometry_qualified":phase=="review_ready","localization_qualified":False,
                "samples":[{k:v for k,v in vars(s).items() if not compact or k!="witnesses_local"} for s in self.samples],
                "heldout":[{**{k:v for k,v in vars(h).items() if k!="sample"},
                    "sample":{k:v for k,v in vars(h.sample).items() if not compact or k!="witnesses_local"}}
                    for h in self.holdouts]}


def _line(n1,d1,n2,d2,policy):
    A=np.asarray([n1,n2],dtype=np.float64)
    direction=np.cross(A[0],A[1])
    length=np.linalg.norm(direction)
    if length<math.sin(math.radians(policy.min_corner_angle_deg)):
        return None
    direction/=length
    if direction[np.argmax(np.abs(direction))]<0:
        direction=-direction
    point=A.T@np.linalg.solve(A@A.T,[d1,d2])
    return point,direction


def adjacent_edge(a,b,policy=StructuralPolicy()):
    """Intersection must be supported near the same physical edge.

    Nonparallel infinite planes always intersect. A corner is creditable
    only when BOTH actual patches approach that line and overlap a measured
    interval along it, in the same scan.
    """
    if (a.capture_id!=b.capture_id or a.stamp_ns!=b.stamp_ns or a.cloud_frame!=b.cloud_frame
            or a.sensor_origin_world!=b.sensor_origin_world or a.sensor_quaternion_world!=b.sensor_quaternion_world):
        return None
    line=_line(a.normal_local,a.offset_local,b.normal_local,b.offset_local,policy)
    if line is None:return None
    point,direction=line
    intervals=[]
    for sample in (a,b):
        delta=np.asarray(sample.witnesses_local)-point
        along=delta@direction
        across=delta-along[:,None]*direction
        near=np.linalg.norm(across,axis=1)<=policy.edge_gap_m
        if np.count_nonzero(near)<policy.min_shared_witnesses:
            return None
        intervals.append((float(along[near].min()),float(along[near].max())))
    lo=max(x[0] for x in intervals);hi=min(x[1] for x in intervals)
    if hi-lo<policy.min_edge_overlap_m:
        return None
    # A representative point on the observed line interval is equation
    # provenance, not a repeatable coordinate along the line.
    local_point=point+direction*((lo+hi)/2.)
    return {"capture_id":a.capture_id,"stamp_ns":a.stamp_ns,"cloud_frame":a.cloud_frame,
            "point_on_line_local":vec(local_point),"direction_local":vec(direction),
            "observed_interval_m":hi-lo,"point_on_line_world":vec(a.rotation@local_point+a.sensor_origin_world),
            "direction_world":vec(a.rotation@direction)}


def review_edges(tracks,policy,common,retained=False):
    """Co-observed plane pairs only; no fabricated point on an infinite line."""
    active=[t for _,t in sorted(tracks.items()) if t.reference is not None]
    rows=[]
    for i,a in enumerate(active):
        for b in active[i+1:]:
            ra,rb=a.reference,b.reference
            ln=_line(ra.normal_world,ra.offset_world,rb.normal_world,rb.offset_world,policy)
            if ln is None:
                continue
            training=[]
            by={s.capture_id:s for s in b.samples}
            for s in a.samples:
                if s.capture_id in by:
                    edge=adjacent_edge(s,by[s.capture_id],policy)
                    if edge is not None:training.append(edge)
            if len(training)<common.min_reference_views:
                continue
            p,d=ln
            center=np.mean([e["point_on_line_world"] for e in training],axis=0)
            anchor=p+d*((center-p)@d)
            heldout=[]
            by={h.sample.capture_id:h.sample for h in b.holdouts}
            for h in a.holdouts:
                s=h.sample
                if s.capture_id not in by:continue
                e=adjacent_edge(s,by[s.capture_id],policy)
                if e is None:continue
                delta=np.asarray(e["point_on_line_world"])-anchor
                residual=float(np.linalg.norm(delta-d*(delta@d)))
                angular=angle(d,e["direction_world"],unsigned=True)
                e["line_residual_m"]=residual;e["line_angle_deg"]=angular
                e["accepted"]=residual<=policy.max_edge_error_m and angular<=policy.max_normal_error_deg
                heldout.append(e)
            # Reject a conflicting co-observed edge, even if both planes'
            # individual scalar residuals were inside their bounds.
            ready=(sum(e["accepted"] for e in heldout)>=common.min_holdout_views
                   and all(e["accepted"] for e in heldout))
            phase="retained" if retained else "review_ready" if ready else "reference_ready"
            rows.append({"plane_ids":[a.plane_id,b.plane_id],"reference_type":"structural_edge",
                "phase":phase,"point_on_line_world":vec(anchor),"direction_world":vec(d),
                "canonical_center_world":None,"training":training,"heldout":heldout,
                "translation_observable_basis":_basis(d).T.tolist() if ready else [],
                "translation_nullspace_world":[vec(d)] if ready else [],
                "sigma_m":(ra.sigma_m+rb.sigma_m)/np.linalg.norm(np.cross(ra.normal_world,rb.normal_world)),
                "geometry_qualified":phase=="review_ready","localization_qualified":False})
    return rows


@dataclass
class StructuralObject:
    instance_id: int
    label: str
    context: ObbContext
    generation: int = 1
    planes: dict = field(default_factory=dict)
    next_plane: int = 1
    revoked: bool = False
    retained: bool = False
    reason: str = "collecting"
    last_capture: int = -1
    last_stamp_ns: int = -1
    last_observed: float = 0.

    def anchors(self):
        return {a for p in self.planes.values() for a in p.anchors()}

    def reference_anchors(self):
        return {i for p in self.planes.values() if p.reference for i in p.reference.capture_ids}

    def revoke(self,reason):
        if self.revoked and self.reason==reason:return False
        for p in self.planes.values():p.revoke(reason)
        self.revoked=True;self.retained=False;self.reason=reason;self.generation+=1
        return True

    def observe(self,samples,policy,common):
        """Track same physical patches and freeze before independent revisits."""
        prior={i:p.reference for i,p in self.planes.items() if p.reference is not None}
        pending=[];attempts=[];used=set()
        for s in samples:
            match=[];displaced=[]
            for i,p in self.planes.items():
                if p.revoked:continue
                a,d,o=p.comparison(s,policy,common)
                if a<=policy.max_match_angle_deg and o>=policy.min_overlap_fraction:
                    if d<=policy.max_match_distance_m:match.append(i)
                    else:displaced.append(i)
            if len(match)>1 or (match and displaced) or any(i in used for i in match):
                for i in set(match+displaced):self.planes[i].revoke("ambiguous_plane_correspondence")
                attempts.append({"reason":"ambiguous_plane_correspondence"});continue
            if displaced:
                for i in displaced:self.planes[i].revoke("overlapping_plane_displaced")
                attempts.append({"reason":"overlapping_plane_displaced"});continue
            if match:
                i=match[0];p=self.planes[i]
            else:
                # Reclaim revoked slots without reusing their IDs.
                if len(self.planes)>=policy.max_planes_per_object:
                    for i in sorted(self.planes):
                        if self.planes[i].revoked:
                            del self.planes[i];break
                if len(self.planes)>=policy.max_planes_per_object:
                    attempts.append({"reason":"plane_capacity"});continue
                i=self.next_plane;self.next_plane+=1;p=PlaneTrack(i);self.planes[i]=p
            used.add(i)
            if i in prior:
                pending.append((i,s));continue
            # Before freeze, repeatability and normal agreement are required
            # even for too-close views that cannot earn independent credit.
            if p.samples:
                if any(angle(s.normal_world,o.normal_world)>policy.max_normal_error_deg or
                       abs(np.asarray(o.normal_world)@(np.asarray(s.support_center_world)-o.support_center_world))
                       >common.max_face_spread_m for o in p.samples):
                    p.revoke("inconsistent_training_plane")
                    attempts.append({"plane_id":i,"reason":p.reason});continue
            if len(p.samples)<common.max_views_per_face and independent(s,p.samples,common):
                p.samples.append(s)
            p.reference=freeze_plane(p.samples,policy,common)
            if p.reference is None and len(p.samples)>=common.min_reference_views:
                p.revoke("inconsistent_frozen_plane")
            else:
                p.reason="awaiting_independent_revisit" if p.reference else "collecting_independent_views"
            attempts.append({"plane_id":i,"reason":p.reason})
        refs=self.reference_anchors()
        for p in self.planes.values():
            p.holdouts=[h for h in p.holdouts if h.sample.capture_id not in refs]
        heldout=[]
        for i,s in pending:
            p=self.planes[i]
            if p.revoked or p.reference is None:continue
            h=compare_plane(s,prior[i],policy,common)
            diag={"plane_id":i,"distance_residual_m":h.distance_residual_m,
                  "normal_residual_deg":h.normal_residual_deg,"overlap_fraction":h.overlap_fraction}
            if (abs(h.distance_residual_m)>common.max_holdout_error_m
                    or h.normal_residual_deg>policy.max_normal_error_deg):
                p.revoke("heldout_plane_conflict");attempts.append({**diag,"reason":p.reason});continue
            if s.capture_id in refs:
                reason="reference_capture_not_holdout"
            elif s.stamp_ns-p.reference.frozen_stamp_ns<policy.min_revisit_gap_sec*1e9:
                reason="same_pass_holdout"
            elif not independent(s,p.samples+[x.sample for x in p.holdouts],common):
                reason="reused_viewpoint"
            elif len(p.holdouts)>=common.max_views_per_face:
                reason="holdout_capacity"
            else:
                p.holdouts.append(h);heldout.append((i,h));reason="independent_revisit_agrees"
            p.reason=reason;attempts.append({**diag,"reason":reason})
        if samples:
            self.retained=False;self.generation+=1
            self.reason="measured_structural_patches"
        return heldout,attempts

    def record(self,policy,common,compact=False):
        planes=[p.record(common,self.retained,compact) for _,p in sorted(self.planes.items())]
        edges=review_edges(self.planes,policy,common,self.retained)
        ready=any(p["geometry_qualified"] for p in planes)
        phase=("revoked" if self.revoked else "retained" if self.retained else "review_ready" if ready else
               "reference_ready" if any(p.reference for p in self.planes.values()) else "collecting")
        return {"id":self.instance_id,"label":self.label,"generation":self.generation,
            "phase":phase,"reason":self.reason,"context":asdict(self.context),
            "reference_anchors":sorted(self.reference_anchors()),"last_capture":self.last_capture,
            "last_stamp_ns":self.last_stamp_ns,"planes":planes,"edges":edges,
            "geometry_qualified":ready and phase=="review_ready","canonical_center_world":None,
            "localization_qualified":False}


def _eligible(obj,m,common):
    if m.is_dynamic(obj):return "moving_or_dynamic"
    if obj.label not in common.static_labels:return "not_static_candidate"
    scores=sorted(obj.label_belief.values(),reverse=True)
    if (not scores or scores[0]<common.min_label_confidence or
            (len(scores)>1 and scores[0]-scores[1]<common.min_label_margin)):
        return "ambiguous_label"
    if obj.status not in (ObjectStatus.ACTIVE,ObjectStatus.OCCLUDED) or not m.has_trusted_geometry(obj):
        return "geometry_untrusted"
    if (len(obj.point_capture)!=len(obj.points_world) or not len(obj.point_capture)
            or np.any(obj.point_capture<0)):
        return "geometry_unplaced"
    return None


class StructuralTracker:
    def __init__(self,policy=StructuralPolicy(),common=LandmarkPolicy(),normal_policy=ObbPolicy(),context=ObbContext()):
        self.policy=policy;self.common=common;self.normal_policy=normal_policy;self.context=context
        self.entries={}
        self.last_measurements=[];self.last_attempts=[];self.last_metrics={};self.stamp=None

    def clear(self):
        self.entries.clear();self.last_measurements=[];self.last_attempts=[];self.last_metrics={};self.stamp=None

    def priors(self,m):
        return {o.instance_id:(o.label,o.geometry_stamp,_eligible(o,m,self.common)) for o in m.objects.values()
                if o.label in self.common.static_labels}

    def used_captures(self):
        return {a for r in self.entries.values() for a in r.anchors()}

    def revoke_all(self,reason):
        changed=bool(self.last_measurements)
        for r in self.entries.values():changed=r.revoke(reason) or changed
        self.last_measurements=[];self.last_attempts=[]
        return changed

    def _context_matches(self,context):
        return (context.world_frame==self.context.world_frame and context.graph_id==self.context.graph_id
                and context.graph_revision>=self.context.graph_revision)

    def correct(self,m,affected,context):
        changed=bool(self.last_measurements);self.last_measurements=[];self.last_attempts=[]
        context=context or self.context
        if not self._context_matches(context):
            changed=self.revoke_all("graph_context_changed") or changed
        else:
            for i,r in self.entries.items():
                if r.revoked:continue
                obj=m.objects.get(i)
                reason=("graph_corrected_reference" if r.anchors().intersection(affected) else
                        "identity_removed" if obj is None else _eligible(obj,m,self.common))
                if reason is None and obj.label!=r.label:reason="label_changed"
                if reason is None:
                    for plane in r.planes.values():
                        if plane.reference is None:continue
                        w=np.asarray(plane.reference.witnesses_world)
                        bounds=obj.bbox3d
                        if not np.any(np.all((w>=bounds[:3]-self.common.roi_margin_m)&
                                             (w<=bounds[3:]+self.common.roi_margin_m),axis=1)):
                            reason="reference_outside_associated_geometry"
                            break
                if reason:changed=r.revoke(reason) or changed
        self.context=context
        return changed

    def _prune(self):
        while (len(self.entries)>min(self.common.max_landmarks,self.policy.max_objects) or
                len(self.used_captures())>min(self.common.max_retained_anchors,self.policy.max_retained_anchors)):
            i=min(self.entries,key=lambda i:(not self.entries[i].revoked,self.entries[i].last_observed,i))
            del self.entries[i]

    def update(self,m,obs,priors,ids,fusion_points,blocked,context,min_depth,max_depth):
        from semantic_mapping.object_map import voxel_downsample
        start=time.perf_counter();c=self.common;p=self.policy
        self.last_measurements=[];self.last_attempts=[];self.stamp=float(obs.stamp)
        counts=Counter()
        if not self._context_matches(context):self.revoke_all("graph_context_changed")
        self.context=context;revoked=set()
        for i,r in self.entries.items():
            if r.revoked:continue
            obj=m.objects.get(i)
            reason=("identity_changed" if i in blocked else "identity_removed" if obj is None else _eligible(obj,m,c))
            if reason is None and obj.label!=r.label:reason="label_changed"
            if reason is None and self.stamp-r.last_observed>c.max_age_sec:reason="stale_reference"
            if reason:
                r.revoke(reason);revoked.add(i);counts[reason]+=1
            elif obj.status==ObjectStatus.OCCLUDED:r.retained=True
        scan=obs.landmark_scan
        if (scan is None or not obs.detections_evaluated or not m.allow_mask_geometry
                or obs.capture_id<0 or not context.graph_id):
            counts["no_qualified_direct_scan"]+=1
        elif not valid_scan_context(scan):
            counts["invalid_scan_context"]+=1
        elif (not math.isfinite(scan.motion_bound_m) or scan.motion_bound_m<0 or
              (c.max_motion_bound_m>0 and scan.motion_bound_m>c.max_motion_bound_m)):
            counts["scan_motion_bound"]+=1
        else:
            # The ROS producer validated the scan pose/session. Reuse the
            # same source-return selector as O4, never lift a filled pixel.
            projected=None;multiplicity=Counter(ids);diagnostic_fits=0
            for j,i in enumerate(ids):
                d=obs.detections[j];obj=m.objects.get(i);pre=priors.get(i)
                reason=("unmatched" if obj is None else "identity_changed" if (
                    i in blocked or i in revoked or multiplicity[i]!=1) else _eligible(obj,m,c))
                if reason is None:
                    if obj.status!=ObjectStatus.ACTIVE:reason="object_not_active"
                    elif obj.geometry_stamp!=obs.stamp or not len(fusion_points[j]):reason="no_fresh_accepted_3d"
                    elif not d.observed or d.mask is None:reason="no_direct_mask"
                    elif d.label!=obj.label:reason="detection_label_mismatch"
                    elif d.score<c.min_detection_score:reason="low_detection_score"
                if reason is None and (pre is None or pre[0]!=obj.label or pre[1] is None or
                        pre[1]>=obs.stamp or pre[2] is not None):
                    reason="no_prior_trusted_identity"
                r=self.entries.get(i)
                if reason is None and r is not None and (obs.capture_id<=r.last_capture or scan.stamp_ns<=r.last_stamp_ns):
                    reason="reused_capture"
                attempt_base={"id":i,"label":d.label,"direct_score":float(d.score),
                              "capture_id":int(obs.capture_id),"cloud_stamp_ns":int(scan.stamp_ns),
                              "camera":obs.camera_id,"detection_index":j,
                              "object_status":obj.status.value if obj is not None else None,
                              "geometry_hits":int(obj.geometry_hits) if obj is not None else 0,
                              "label_confidence":max(obj.label_belief.values(),default=0.) if obj is not None else None,
                              "accepted_geometry_points":len(fusion_points[j])}
                if reason:
                    counts[reason]+=1
                    attempt={**attempt_base,"reason":reason}
                    # Observation-only diagnosis of a candidate's direct
                    # mask can reveal real planar support even when semantic
                    # trust or identity rejects it. Never enter the registry,
                    # retain its anchors, or award independent view credit.
                    if (d.label in c.static_labels and d.observed and d.mask is not None
                            and diagnostic_fits<p.max_diagnostic_fits
                            and (obj is None or not m.is_dynamic(obj))):
                        diagnostic_fits+=1
                        if projected is None:projected=visible_return_indices(scan,obs.intrinsics,min_depth,max_depth)
                        raw=voxel_downsample(np.ascontiguousarray(mask_returns(scan,projected,d)),m.voxel_size)
                        planes=fit_planes(raw,scan,obs.capture_id,obs.camera_id,context,p,c,self.normal_policy)
                        attempt.update({"diagnostic_raw_voxels":len(raw),
                            "diagnostic_planes":[{**vars(s),
                                "geometry_qualified":False,"localization_qualified":False} for s in planes]})
                        counts["diagnostic_plane_samples"]+=len(planes)
                    self.last_attempts.append(attempt);continue
                if projected is None:projected=visible_return_indices(scan,obs.intrinsics,min_depth,max_depth)
                raw=mask_returns(scan,projected,d)
                world=raw@scan.T_world_from_cloud[:3,:3].T+scan.T_world_from_cloud[:3,3]
                # Only use the current observed AABB as a correspondence/ROI
                # gate. No center, normal, dimensions or point from that map
                # is used in the structural measurement/reference arithmetic.
                bounds=obj.bbox3d
                keep=np.all((world>=bounds[:3]-c.roi_margin_m)&(world<=bounds[3:]+c.roi_margin_m),axis=1)
                raw=voxel_downsample(np.ascontiguousarray(raw[keep]),m.voxel_size)
                if len(raw)>c.max_points:
                    counts["point_budget"]+=1;self.last_attempts.append({**attempt_base,"reason":"point_budget","raw_voxels":len(raw)});continue
                samples=fit_planes(raw,scan,obs.capture_id,obs.camera_id,context,p,c,self.normal_policy)
                if not samples:
                    counts["insufficient_structural_planes"]+=1
                    self.last_attempts.append({**attempt_base,"reason":"insufficient_structural_planes",
                                               "raw_voxels":len(raw)})
                    continue
                if r is None or r.revoked:
                    r=StructuralObject(i,obj.label,context,generation=1 if r is None else r.generation+1,
                                       next_plane=1 if r is None else r.next_plane)
                    self.entries[i]=r
                r.last_observed=self.stamp;r.last_capture=int(obs.capture_id);r.last_stamp_ns=int(scan.stamp_ns)
                held,attempts=r.observe(samples,p,c)
                counts["measured_structural_planes"]+=len(samples)
                counts.update(a["reason"] for a in attempts)
                self.last_attempts.append({**attempt_base,"reason":"measured_structural_planes",
                    "raw_voxels":len(raw),"planes":len(samples),"plane_attempts":attempts,
                    # Complete source-scan witness evidence is optional in
                    # replay artifacts only. It does not enter the registry
                    # except via the existing independent evidence policy.
                    "observed_planes":[{**vars(s),"localization_qualified":False} for s in samples]})
                self.last_measurements.extend({"id":i,"plane_id":plane,**asdict(h),"localization_qualified":False}
                                              for plane,h in held)
        self._prune()
        self.last_measurements=[x for x in self.last_measurements if x["id"] in self.entries]
        self.last_metrics={"total_ms":(time.perf_counter()-start)*1000.,
                           "reasons":dict(counts),"entries":len(self.entries)}

    def snapshot(self,compact=False,attempt_witnesses=False):
        measurements=self.last_measurements if not compact else [
            {**m,"sample":{k:v for k,v in m["sample"].items() if k!="witnesses_local"}}
            for m in self.last_measurements]
        include_attempt_witnesses=not compact or attempt_witnesses
        attempts=self.last_attempts if include_attempt_witnesses else [
            {k:([{f:v for f,v in sample.items() if f!="witnesses_local"} for sample in value]
                if k in ("diagnostic_planes","observed_planes") else value) for k,value in a.items()}
            for a in self.last_attempts]
        return {"version":VERSION,"mode":"structural_shadow","context":asdict(self.context),"stamp":self.stamp,
                "policy":asdict(self.policy),"uncertainty_calibrated":False,"localization_qualified":False,
                "records":[r.record(self.policy,self.common,compact) for _,r in sorted(self.entries.items())],
                "measurements":measurements,"attempts":attempts,"witnesses_included":not compact,
                "attempt_witnesses_included":include_attempt_witnesses}
