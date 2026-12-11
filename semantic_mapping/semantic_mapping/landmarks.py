"""O4 offline/shadow qualification of *measured* box reference coordinates.

An observed OBB is an association/axis prior, never a landmark center.  An
axis enters a frozen reference only after both opposed faces have been
measured by independent, calibrated LiDAR captures. Later held-out captures
must corroborate both faces. Unknown center coordinates remain unknown.
No result from this module is a pose factor or modifies the object map.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from semantic_mapping.oriented_boxes import ObbPolicy, object_normals
from semantic_mapping.persistent_obb import ObbContext, ObbPhase, axis_difference
from semantic_mapping.types import ObjectStatus


REVIEW_VERSION = 1


@dataclass(frozen=True)
class LandmarkPolicy:
    static_labels: tuple[str, ...] = ("traffic sign", "sign", "pole", "bench", "building", "buildings", "building corner")
    min_label_confidence: float = .8
    min_label_margin: float = .2
    min_detection_score: float = .5
    min_baseline_m: float = .5
    min_view_angle_deg: float = 10.
    min_capture_gap_sec: float = .3
    max_age_sec: float = 300.
    # A deskewed scan's acquisition displacement is not a pose error.
    # Optional experiment cap, disabled by default; valid timing and
    # registration are still mandatory in the external observation path.
    max_motion_bound_m: float = 0.
    min_face_points: int = 12
    min_face_patches: int = 3
    face_patch_size_m: float = .25
    min_face_span_m: float = .18
    normal_angle_deg: float = 12.
    max_axis_change_deg: float = 12.
    min_incidence: float = .35
    plane_band_m: float = .06
    min_plane_fraction: float = .7
    max_face_spread_m: float = .12
    min_extent_m: float = .18
    max_extent_m: float = 10.
    roi_margin_m: float = .35
    max_envelope_face_gap_m: float = .25
    min_reference_views: int = 2
    min_holdout_views: int = 1
    max_views_per_face: int = 8
    max_landmarks: int = 128
    max_retained_anchors: int = 4096
    max_points: int = 4096
    # These are conservative *assumed* error floors, not calibrated LIO
    # covariance or estimates obtained by dividing point scatter by N.
    uncertainty_floor_m: float = .1
    max_reference_sigma_m: float = .3
    max_holdout_error_m: float = .2

    def __post_init__(self):
        if (not self.static_labels or any(not isinstance(v, str) or not v for v in self.static_labels)
                or any(not math.isfinite(v) for k,v in vars(self).items() if k != "static_labels")
                or not 0 < self.min_label_confidence <= 1 or not 0 <= self.min_label_margin <= 1
                or not 0 < self.min_detection_score <= 1 or not 0 < self.min_incidence <= 1
                or not 0 < self.min_plane_fraction <= 1
                or not 0 < self.min_view_angle_deg < 90 or not 0 < self.normal_angle_deg < 45
                or not 0 < self.max_axis_change_deg < 45
                or not 0 < self.min_extent_m < self.max_extent_m
                or not 0 < self.uncertainty_floor_m <= self.max_reference_sigma_m
                or self.max_motion_bound_m < 0
                or any(v <= 0 for v in (self.min_baseline_m,self.min_capture_gap_sec,self.max_age_sec,
                    self.face_patch_size_m,self.min_face_span_m,self.plane_band_m,
                    self.max_face_spread_m,self.roi_margin_m,self.max_envelope_face_gap_m,self.max_holdout_error_m))
                or not 2 <= self.min_reference_views <= self.max_views_per_face <= 32
                or not 1 <= self.min_holdout_views <= self.max_views_per_face
                or not 6 <= self.min_face_points <= self.max_points <= 16384
                or not 2 <= self.min_face_patches <= self.min_face_points
                or not 1 <= self.max_landmarks <= 1024
                or not 256 <= self.max_retained_anchors <= 32768
                or any(type(v) is not int for v in (self.min_face_points,self.min_face_patches,
                    self.min_reference_views,self.min_holdout_views,self.max_views_per_face,
                    self.max_landmarks,self.max_retained_anchors,self.max_points))):
            raise ValueError("invalid landmark shadow qualification policy")


@dataclass(frozen=True)
class LandmarkScan:
    """Transient real scan, before raster backprojection, filling or fusion.

    Both point arrays have exactly the same source return order. The raster
    contains only measured nearest depths after footprint visibility; its
    purpose here is to select visible ORIGINAL xyz values, not lift pixels.
    """
    stamp_ns: int
    frame: str
    session: int
    T_world_from_cloud: np.ndarray
    points_cloud: np.ndarray
    points_camera: np.ndarray
    depth: np.ndarray
    motion_bound_m: float


@dataclass(frozen=True)
class FaceSample:
    capture_id: int
    stamp_ns: int
    camera: str
    cloud_frame: str
    session: int
    graph_revision: int
    axis: int
    side: int
    sensor_origin_world: tuple[float, float, float]
    sensor_quaternion_world: tuple[float, float, float, float]
    view_direction_world: tuple[float, float, float]
    axis_local: tuple[float, float, float]
    normal_local: tuple[float, float, float]
    # Actual local plane n.p=d, normal signed toward positive reference axis.
    plane_offset_local: float
    # Measured projection along the given reference axis, not a fitted pose.
    projection_local: float
    coordinate_world: float
    plane_rms_m: float
    normal_error_deg: float
    points: int
    patches: int
    motion_bound_m: float


@dataclass(frozen=True)
class AxisReference:
    axis: int
    negative_face: float
    positive_face: float
    midpoint: float
    half_width: float
    sigma_m: float
    capture_ids: tuple[int, ...]
    frozen_stamp_ns: int


@dataclass(frozen=True)
class Holdout:
    sample: FaceSample
    reference_coordinate_world: float
    center_projection_local: float
    residual_m: float
    measurement_sigma_m: float
    residual_sigma_m: float


def _vec(v):
    return tuple(float(i) for i in v)


def _rotation(yaw):
    c,s = math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


def valid_scan_context(scan):
    T = scan.T_world_from_cloud
    return (type(scan.stamp_ns) is int and scan.stamp_ns >= 0 and bool(scan.frame)
            and type(scan.session) is int and scan.session >= 0 and T.shape == (4,4)
            and np.isfinite(T).all()
            and np.allclose(T[3],[0.,0.,0.,1.],rtol=0.,atol=1e-6)
            and np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),rtol=0.,atol=1e-6)
            and np.linalg.det(T[:3,:3]) > 0)


def visible_return_indices(scan, intrinsics, min_depth=0., max_depth=math.inf):
    """Reproduce measured raster pixel selection, retaining source indices."""
    p = np.asarray(scan.points_camera, dtype=np.float64)
    raw = np.asarray(scan.points_cloud)
    if p.ndim != 2 or p.shape[1] != 3 or raw.shape != p.shape or scan.depth.shape != (intrinsics.height,intrinsics.width):
        raise ValueError("misaligned landmark scan")
    z = p[:,2]
    good = np.isfinite(p).all(axis=1) & np.isfinite(raw).all(axis=1) & (z > max(1e-6,min_depth)) & (z <= max_depth)
    ids = np.flatnonzero(good)
    if not len(ids):
        return ids,ids,ids
    pixels = (intrinsics.K@p[ids].T).T
    xy = pixels[:,:2]/pixels[:,2,None]
    # Filter before conversion to integer; also exclude the image border
    # where a mask cannot provide an interior pixel neighborhood.
    valid = np.isfinite(xy).all(axis=1) & (xy[:,0] >= .5) & (xy[:,0] < intrinsics.width-1.5) & (
        xy[:,1] >= .5) & (xy[:,1] < intrinsics.height-1.5)
    ids = ids[valid]
    u,v = np.rint(xy[valid]).astype(np.int64).T
    valid = (u > 0) & (u < intrinsics.width-1) & (v > 0) & (v < intrinsics.height-1)
    ids,u,v = ids[valid],u[valid],v[valid]
    depth = scan.depth[v,u]
    valid = np.isfinite(depth) & (depth > 0) & (np.abs(z[ids]-depth) <= 1e-7*np.maximum(1.,z[ids]))
    return ids[valid],u[valid],v[valid]


def mask_return_indices(projected, detection):
    """Source return IDs from direct mask interiors, shared across cameras."""
    if not detection.observed or detection.mask is None:
        return np.empty(0,dtype=np.int64)
    ids,u,v = projected
    m = detection.mask
    keep = m[v,u] & m[v,u-1] & m[v,u+1] & m[v-1,u] & m[v+1,u]
    return ids[keep]


def mask_returns(scan, projected, detection):
    """Interior direct instance pixels only: never filled or held masks."""
    return np.asarray(scan.points_cloud[mask_return_indices(projected,detection)],dtype=np.float64)


def _dominant_band(coord, band):
    # Densest interval of width 2*band, deterministic tie to lower offset.
    order = np.argsort(coord,kind="stable")
    sorted_coord = coord[order]
    ends = np.searchsorted(sorted_coord,sorted_coord+2.*band,side="right")
    i = int(np.argmax(ends-np.arange(len(order))))
    return order[i:ends[i]]


def fit_face_samples(points, scan, capture_id, camera, context, basis,
                     policy=LandmarkPolicy(), normal_policy=ObbPolicy()):
    """Fit only measured planar patches in the original scan frame.

    The frozen world basis selects axes, never their center coordinates.
    Its projection into this capture uses the supplied orientation prior;
    the emitted measured normal and plane intercept remain local.
    """
    points = np.asarray(points,dtype=np.float64)
    if len(points) < policy.min_face_points:
        return []
    T = np.asarray(scan.T_world_from_cloud,dtype=np.float64)
    R,t = T[:3,:3],T[:3,3]
    axes = R.T@basis
    normals,reliable,_,_ = object_normals(points,normal_policy)
    local = points@axes
    alignment = normals@axes
    dominant = np.argmax(np.abs(alignment),axis=1)
    out = []
    cos_limit = math.cos(math.radians(policy.normal_angle_deg))
    for axis in range(3):
        aligned = np.flatnonzero(reliable & (dominant == axis) & (np.abs(alignment[:,axis]) >= cos_limit))
        if len(aligned) < policy.min_face_points:
            continue
        subset = aligned[_dominant_band(local[aligned,axis],policy.plane_band_m)]
        if (len(subset) < policy.min_face_points or len(subset) < policy.min_plane_fraction*len(aligned)):
            continue
        xy = local[subset][:,[j for j in range(3) if j != axis]]
        if np.any(np.ptp(xy,axis=0) < policy.min_face_span_m):
            continue
        patches = len(np.unique(np.floor((xy-xy.min(axis=0))/policy.face_patch_size_m),axis=0))
        if patches < policy.min_face_patches:
            continue
        measurements = points[subset]
        mean = measurements.mean(axis=0)
        direction = -mean
        distance = np.linalg.norm(direction)
        if distance <= 1e-6:
            continue
        direction /= distance
        incidence = float(direction@axes[:,axis])
        if abs(incidence) < policy.min_incidence:
            continue
        centered = measurements-mean
        eigen,vectors = np.linalg.eigh(centered.T@centered/len(measurements))
        if eigen[1] < 1e-6 or eigen[0] > .1*max(eigen.sum(),1e-12):
            continue
        normal = vectors[:,0]
        if normal@axes[:,axis] < 0:
            normal = -normal
        cosine = float(np.clip(normal@axes[:,axis],-1.,1.))
        if cosine < cos_limit:
            continue
        projection = float(np.median(local[subset,axis]))
        rms = float(np.sqrt(np.mean((local[subset,axis]-projection)**2)))
        if rms > policy.plane_band_m:
            continue
        side = 1 if incidence > 0. else -1
        out.append(FaceSample(
            int(capture_id),int(scan.stamp_ns),camera,scan.frame,int(scan.session),context.graph_revision,
            axis,side,_vec(t),_vec(Rotation.from_matrix(R).as_quat()),_vec(R@direction),
            _vec(axes[:,axis]),_vec(normal),float(normal@mean),
            projection,float(projection+basis[:,axis]@t),rms,math.degrees(math.acos(cosine)),
            int(len(subset)),int(patches),float(scan.motion_bound_m)))
    return out


def independent(sample, previous, policy):
    """Each counted view has distinct scan, time, baseline AND direction."""
    origin = np.asarray(sample.sensor_origin_world)
    direction = np.asarray(sample.view_direction_world)
    cos_limit = math.cos(math.radians(policy.min_view_angle_deg))
    for old in previous:
        if (sample.capture_id == old.capture_id or sample.stamp_ns == old.stamp_ns
                or abs(sample.stamp_ns-old.stamp_ns) < policy.min_capture_gap_sec*1e9
                or np.linalg.norm(origin-old.sensor_origin_world) < policy.min_baseline_m
                or direction@old.view_direction_world > cos_limit):
            return False
    return True


def _reference(axis, samples, policy):
    neg,pos = samples.get((axis,-1),[]),samples.get((axis,1),[])
    if min(len(neg),len(pos)) < policy.min_reference_views:
        return None
    lo,hi = (np.asarray([s.coordinate_world for s in side]) for side in (neg,pos))
    lower,upper = float(np.median(lo)),float(np.median(hi))
    width = upper-lower
    if not policy.min_extent_m <= width <= policy.max_extent_m:
        return None
    spread = max(float(np.ptp(lo)),float(np.ptp(hi)))
    # Full spread, not standard error of individual point samples.
    sigma = policy.uncertainty_floor_m+spread+max(s.plane_rms_m for s in neg+pos)
    if spread > policy.max_face_spread_m or sigma > policy.max_reference_sigma_m:
        return None
    return AxisReference(axis,lower,upper,(lower+upper)/2.,width/2.,sigma,
                         tuple(sorted({s.capture_id for s in neg+pos})),
                         max(s.stamp_ns for s in neg+pos))


def _holdout(sample, reference, policy):
    reference_face = reference.midpoint+sample.side*reference.half_width
    # Error budget sums rather than assuming independent point/pose terms.
    sigma = policy.uncertainty_floor_m+sample.plane_rms_m+reference.sigma_m
    return Holdout(sample,reference.midpoint,sample.projection_local-sample.side*reference.half_width,
                   sample.coordinate_world-reference_face,sigma,sigma+reference.sigma_m)


@dataclass
class LandmarkRecord:
    instance_id: int
    label: str
    yaw: float
    context: ObbContext
    generation: int = 1
    basis_anchors: tuple[int,...] = ()
    seed_obb_generation: int = 0
    phase: str = "collecting"
    reason: str = "waiting_for_opposed_faces"
    samples: dict = field(default_factory=dict)
    references: dict[int,AxisReference] = field(default_factory=dict)
    holdouts: dict = field(default_factory=dict)
    last_capture: int = -1
    last_stamp_ns: int = -1
    last_observed: float = 0.

    @property
    def basis(self):
        return _rotation(self.yaw)

    def anchors(self):
        return set(self.basis_anchors) | {s.capture_id for batch in self.samples.values() for s in batch} | {
            h.sample.capture_id for batch in self.holdouts.values() for h in batch}

    def reference_anchors(self):
        return set(self.basis_anchors) | {a for ref in self.references.values() for a in ref.capture_ids}

    def qualified_axes(self,policy):
        return tuple(axis for axis in sorted(self.references) if all(
            len(self.holdouts.get((axis,side),[])) >= policy.min_holdout_views for side in (-1,1)))

    def revoke(self,reason):
        if self.phase == "revoked" and self.reason == reason:
            return False
        self.phase = "revoked"
        self.reason = reason
        self.samples.clear();self.references.clear();self.holdouts.clear()
        self.basis_anchors = ()
        self.generation += 1
        return True

    def observe(self,samples,policy):
        """Freeze reference axes; a sample cannot validate its own reference."""
        if not samples:
            return [],"insufficient_measured_planes"
        prior = dict(self.references)
        # Reject a conflicting independently measured patch even when the
        # view is too close to count as another confirmation.
        for s in samples:
            old = self.samples.get((s.axis,s.side),[])
            if s.axis in prior:
                h = _holdout(s,prior[s.axis],policy)
                if abs(h.residual_m) > policy.max_holdout_error_m:
                    self.revoke("heldout_face_conflict")
                    return [],self.reason
            elif old and max(abs(s.coordinate_world-o.coordinate_world) for o in old) > policy.max_face_spread_m:
                self.revoke("inconsistent_face_location")
                return [],self.reason
        for s in samples:
            if s.axis in prior:
                continue
            batch = self.samples.setdefault((s.axis,s.side),[])
            if len(batch) < policy.max_views_per_face and independent(s,batch,policy):
                batch.append(s)
        for axis in range(3):
            if axis not in prior:
                ref = _reference(axis,self.samples,policy)
                if ref is not None:
                    self.references[axis] = ref
        # Ref axes may mature at different times. Permanently exclude all
        # reference capture IDs from the combined held-out evidence set.
        anchors = self.reference_anchors()
        for key,batch in self.holdouts.items():
            self.holdouts[key] = [h for h in batch if h.sample.capture_id not in anchors]
        measurements = []
        for s in samples:
            ref = prior.get(s.axis)
            if ref is None or s.capture_id in anchors or s.stamp_ns <= ref.frozen_stamp_ns:
                continue
            h = _holdout(s,ref,policy)
            key = (s.axis,s.side)
            previous = self.samples.get(key,[])+[m.sample for m in self.holdouts.get(key,[])]
            if independent(s,previous,policy):
                batch = self.holdouts.setdefault(key,[])
                if len(batch) < policy.max_views_per_face:
                    batch.append(h)
                    measurements.append(h)
        self.generation += 1
        ready = self.qualified_axes(policy)
        self.phase = "review_ready" if ready else "reference_ready" if self.references else "collecting"
        blocked_pair = any(all(len(self.samples.get((i,side),[])) >= policy.min_reference_views
                             for side in (-1,1)) for i in range(3))
        self.reason = ("heldout_face_pairs_agree" if ready else "awaiting_disjoint_holdouts" if self.references
                     else "degenerate_or_uncertain_face_pair" if blocked_pair else "waiting_for_opposed_faces")
        return measurements,self.reason

    def record(self,policy):
        axes = self.qualified_axes(policy)
        coords = [self.references[i].midpoint if i in axes else None for i in range(3)]
        center = _vec(self.basis@coords) if len(axes) == 3 else None
        return {"id":self.instance_id,"label":self.label,"generation":self.generation,
                "phase":self.phase,"reason":self.reason,"context":asdict(self.context),
                "basis_world":self.basis.tolist(),"reference_type":"opposed_face_midpoint",
                "canonical_coordinates":coords,"center_world":center,
                "observable_axes":[{"axis":i,"direction_world":_vec(self.basis[:,i]),
                                    "variance_m2":self.references[i].sigma_m**2} for i in axes],
                "axis_review":[{"axis":i,
                    "reference_views":[len(self.samples.get((i,side),[])) for side in (-1,1)],
                    "holdout_views":[len(self.holdouts.get((i,side),[])) for side in (-1,1)],
                    "status":"revoked" if self.phase == "revoked" else "review_ready" if i in axes else
                        "awaiting_disjoint_holdouts" if i in self.references else
                        "degenerate_or_uncertain_face_pair" if all(
                            len(self.samples.get((i,side),[])) >= policy.min_reference_views for side in (-1,1))
                        else "insufficient_opposed_views"} for i in range(3)],
                "geometry_qualified":bool(axes) and self.phase == "review_ready",
                "localization_qualified":False,
                "last_capture":self.last_capture,"last_stamp_ns":self.last_stamp_ns,
                "reference_anchors":sorted(self.reference_anchors()),
                "basis_anchors":list(self.basis_anchors),"seed_obb_generation":self.seed_obb_generation,
                "faces":[asdict(s) for key in sorted(self.samples) for s in self.samples[key]],
                "references":[asdict(r) for _,r in sorted(self.references.items())],
                "heldout":[asdict(h) for key in sorted(self.holdouts) for h in self.holdouts[key]]}


def _eligible(obj, object_map, policy):
    if object_map.is_dynamic(obj):
        return "moving_or_dynamic"
    if obj.label not in policy.static_labels:
        return "not_static_candidate"
    scores = sorted(obj.label_belief.values(),reverse=True)
    if not scores or scores[0] < policy.min_label_confidence or (
            len(scores) > 1 and scores[0]-scores[1] < policy.min_label_margin):
        return "ambiguous_label"
    if obj.status not in (ObjectStatus.ACTIVE,ObjectStatus.OCCLUDED) or not object_map.has_trusted_geometry(obj):
        return "geometry_untrusted"
    state = obj.obb_state
    if (state is None or state.phase not in (ObbPhase.CURRENT,ObbPhase.RETAINED)
            or not state.placement_valid or state.estimate is None or state.estimate.yaw is None
            or not state.estimate.anchors_complete):
        return "obb_not_confirmed"
    return None


class LandmarkTracker:
    """Bounded review-only registry, explicitly disjoint from map policy."""
    def __init__(self,policy=LandmarkPolicy(),normal_policy=ObbPolicy(),context=ObbContext()):
        self.policy = policy
        self.normal_policy = normal_policy
        self.context = context
        self.entries: dict[int,LandmarkRecord] = {}
        self.last_measurements = []
        self.last_attempts = []
        self.last_metrics = {}
        self.stamp = None

    def clear(self):
        self.entries.clear()
        self.last_measurements = []
        self.last_attempts = []
        self.last_metrics = {}
        self.stamp = None

    def used_captures(self):
        return {a for rec in self.entries.values() for a in rec.anchors()}

    def priors(self,object_map):
        # Immutable OBB generations before the current frame's fusion.
        return {o.instance_id:(o.label,o.status,o.obb_state) for o in object_map.objects.values()
                if o.label in self.policy.static_labels and o.obb_state is not None}

    def revoke_all(self,reason):
        changed = bool(self.last_measurements)
        for rec in self.entries.values():
            changed = rec.revoke(reason) or changed
        self.last_measurements = []
        self.last_attempts = []
        return changed

    def _context_matches(self,context):
        return context.world_frame == self.context.world_frame and context.graph_id == self.context.graph_id and (
            context.graph_revision >= self.context.graph_revision)

    def correct(self,object_map,deltas,context):
        """Do not transform a reviewed reference with a new pose assumption.

        Any changed contributing capture invalidates it. Rebuild from new
        independent measurements; no synthetic correction is evidence.
        """
        if context is None:
            context = self.context
        changed = bool(self.last_measurements)
        self.last_measurements = []
        self.last_attempts = []
        if not self._context_matches(context):
            changed = self.revoke_all("graph_context_changed") or changed
        else:
            for i,rec in self.entries.items():
                if rec.phase == "revoked":
                    continue
                obj = object_map.objects.get(i)
                reason = ("graph_corrected_reference" if rec.anchors().intersection(deltas) else
                        "identity_removed" if obj is None else _eligible(obj,object_map,self.policy))
                if reason is None and obj.label != rec.label:
                    reason = "label_changed"
                if reason is None and axis_difference(obj.obb_state.estimate.yaw,rec.yaw) > math.radians(self.policy.max_axis_change_deg):
                    reason = "orientation_changed"
                if reason:
                    changed = rec.revoke(reason) or changed
        self.context = context
        return changed

    def _prune(self):
        while (len(self.entries) > self.policy.max_landmarks or
                len(self.used_captures()) > self.policy.max_retained_anchors):
            i = min(self.entries,key=lambda k:(self.entries[k].phase != "revoked",
                                            self.entries[k].last_observed,k))
            del self.entries[i]

    def update(self,object_map,observation,priors,ids,fusion_points,blocked_ids,context,min_depth,max_depth):
        from semantic_mapping.object_map import voxel_downsample
        start = time.perf_counter();policy = self.policy
        counts = Counter()
        self.last_attempts = [];self.last_measurements = []
        self.stamp = float(observation.stamp)
        if not self._context_matches(context):
            self.revoke_all("graph_context_changed")
        self.context = context
        revoked = set()
        # Revoke even on frames without a direct measurement.
        for i,rec in self.entries.items():
            if rec.phase == "revoked":
                continue
            obj = object_map.objects.get(i)
            reason = ("identity_changed" if i in blocked_ids else "identity_removed" if obj is None else
                    _eligible(obj,object_map,policy))
            if reason is None and obj.label != rec.label:
                reason = "label_changed"
            if reason is None and axis_difference(obj.obb_state.estimate.yaw,rec.yaw) > math.radians(policy.max_axis_change_deg):
                reason = "orientation_changed"
            if reason is None and self.stamp-rec.last_observed > policy.max_age_sec:
                reason = "stale_reference"
            if reason:
                rec.revoke(reason);revoked.add(i);counts[reason] += 1
            elif obj.status == ObjectStatus.OCCLUDED and rec.phase != "retained":
                rec.phase = "retained";rec.reason = "occluded";rec.generation += 1
            # A retained reference becomes current only in observe(), not
            # just because a 2D identity or another object was observed.
        scan = observation.landmark_scan
        if (scan is None or not observation.detections_evaluated or not object_map.allow_mask_geometry
                or observation.capture_id < 0 or not context.graph_id):
            counts["no_qualified_direct_scan"] += 1
        elif not valid_scan_context(scan):
            counts["invalid_scan_context"] += 1
        elif (not math.isfinite(scan.motion_bound_m) or scan.motion_bound_m < 0
                or (policy.max_motion_bound_m > 0 and scan.motion_bound_m > policy.max_motion_bound_m)):
            counts["scan_motion_bound"] += 1
        else:
            multiplicity = Counter(ids)
            projected = None
            for j,i in enumerate(ids):
                d = observation.detections[j]
                obj = object_map.objects.get(i)
                pre = priors.get(i)
                reason = ("unmatched" if obj is None else "identity_changed" if i in blocked_ids or i in revoked
                        or multiplicity[i] != 1 else _eligible(obj,object_map,policy))
                if reason is None and (obj.status != ObjectStatus.ACTIVE or obj.geometry_stamp != observation.stamp
                        or not len(fusion_points[j]) or not d.observed or d.mask is None
                        or d.label != obj.label or d.score < policy.min_detection_score):
                    reason = "not_direct_accepted_geometry"
                if reason is None and (pre is None or pre[0] != obj.label or pre[1] not in (
                        ObjectStatus.ACTIVE,ObjectStatus.OCCLUDED) or pre[2].phase not in (
                        ObbPhase.CURRENT,ObbPhase.RETAINED) or not pre[2].placement_valid
                        or pre[2].estimate is None or not pre[2].estimate.anchors_complete
                        or pre[2].estimate.geometry_stamp >= observation.stamp
                        or pre[2].estimate.context.graph_id != context.graph_id
                        or pre[2].estimate.context.world_frame != context.world_frame
                        or pre[2].estimate.context.graph_revision > context.graph_revision):
                    reason = "no_prior_confirmed_axes"
                rec = self.entries.get(i)
                if reason is None and rec is not None and (
                        observation.capture_id <= rec.last_capture or scan.stamp_ns <= rec.last_stamp_ns):
                    reason = "reused_capture"
                if reason:
                    counts[reason] += 1
                    self.last_attempts.append({"id":i,"label":d.label,"reason":reason})
                    continue
                if projected is None:
                    projected = visible_return_indices(scan,observation.intrinsics,min_depth,max_depth)
                raw = mask_returns(scan,projected,d)
                # Current OBB is only a background/ROI gate. The fit uses
                # the exact raw scan points and PREVIOUS frozen axes.
                current = obj.obb_state.estimate
                world = raw@scan.T_world_from_cloud[:3,:3].T+scan.T_world_from_cloud[:3,3]
                box_basis = Rotation.from_quat(current.quaternion).as_matrix()
                local = (world-current.center)@box_basis
                keep = np.all(np.abs(local) <= np.asarray(current.dimensions)/2.+policy.roi_margin_m,axis=1)
                raw = voxel_downsample(np.ascontiguousarray(raw[keep]),object_map.voxel_size)
                if len(raw) > policy.max_points:
                    counts["point_budget"] += 1
                    self.last_attempts.append({"id":i,"label":d.label,"reason":"point_budget"})
                    continue
                if rec is None or rec.phase == "revoked":
                    rec = LandmarkRecord(i,obj.label,pre[2].estimate.yaw,context,
                                       generation=1 if rec is None else rec.generation+1,
                                       basis_anchors=pre[2].estimate.anchors,seed_obb_generation=pre[2].generation,
                                       last_observed=self.stamp)
                    self.entries[i] = rec
                rec.last_capture = int(observation.capture_id)
                rec.last_stamp_ns = int(scan.stamp_ns)
                samples = fit_face_samples(raw,scan,observation.capture_id,observation.camera_id,context,
                                         rec.basis,policy,self.normal_policy)
                # Reject interior patches (e.g. a bench back against a
                # seat). The existing observed envelope supplies only a
                # conservative outer-face gate, not measured coordinates.
                projected_half = (np.asarray(current.dimensions)/2.)@np.abs(box_basis.T@rec.basis)
                projected_center = np.asarray(current.center)@rec.basis
                samples = [s for s in samples if abs(s.coordinate_world-(projected_center[s.axis] +
                    s.side*projected_half[s.axis])) <= policy.max_envelope_face_gap_m]
                if samples:
                    rec.last_observed = self.stamp
                residuals = [{"axis":s.axis,"side":s.side,"residual_m":_holdout(
                    s,rec.references[s.axis],policy).residual_m} for s in samples
                    if s.axis in rec.references]
                measurements,reason = rec.observe(samples,policy)
                counts[reason] += 1
                self.last_attempts.append({"id":i,"label":d.label,"reason":reason,
                    "raw_voxels":len(raw),"faces":len(samples),"face_samples":[asdict(s) for s in samples],
                    "residuals_before_gate":residuals})
                self.last_measurements.extend({"id":i,"generation":rec.generation,**asdict(m),
                    "axis_world":_vec(rec.basis[:,m.sample.axis]),
                    "axis_review_ready":m.sample.axis in rec.qualified_axes(policy),"localization_qualified":False}
                    for m in measurements)
        self._prune()
        self.last_measurements = [m for m in self.last_measurements if m["id"] in self.entries]
        self.last_metrics = {"total_ms":(time.perf_counter()-start)*1000.,"reasons":dict(counts),
                           "entries":len(self.entries),"review_ready":sum(
                               r.phase == "review_ready" for r in self.entries.values())}

    def snapshot(self):
        return {"version":REVIEW_VERSION,"mode":"shadow","context":asdict(self.context),
                "stamp":self.stamp,"policy":asdict(self.policy),"uncertainty_calibrated":False,
                "localization_qualified":False,"records":[r.record(self.policy) for _,r in sorted(self.entries.items())],
                "measurements":self.last_measurements,"attempts":self.last_attempts}
