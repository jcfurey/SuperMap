"""O3: versioned observed OBB state owned by the original object instance.

Only the optional OBB record changes. Identity, AABB association and
occupancy decisions remain authoritative and are not influenced by a
provisional, retained, historical, or unplaced envelope.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import Enum
import hashlib
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from semantic_mapping.oriented_boxes import (
    ObbPolicy, OrientedBoxCache, bounds_at_yaw,
)
from semantic_mapping.types import ObjectStatus


MAX_ANCHORS = 256
OBB_STATE_VERSION = 1


class ObbPhase(str, Enum):
    PROVISIONAL = "provisional"
    CURRENT = "current"
    RETAINED = "retained"
    HISTORICAL = "historical"
    UNPLACED = "unplaced"
    INVALID = "invalid"


@dataclass(frozen=True)
class ObbContext:
    world_frame: str = "map"
    graph_id: str = ""
    graph_revision: int = 0

    def __post_init__(self):
        if (not isinstance(self.world_frame, str) or not self.world_frame
                or not isinstance(self.graph_id, str)
                or type(self.graph_revision) is not int or self.graph_revision < 0):
            raise ValueError("invalid OBB graph context")


@dataclass(frozen=True)
class ObbTemporalPolicy:
    confirm_hits: int = 2
    switch_angle_deg: float = 12.
    confirm_angle_deg: float = 8.
    deadband_deg: float = 3.
    hold_inlier_margin: float = .05
    max_anchors: int = MAX_ANCHORS

    def __post_init__(self):
        if (not 1 <= self.confirm_hits <= 32
                or not 0 <= self.deadband_deg < self.confirm_angle_deg <= self.switch_angle_deg < 45
                or not 0 <= self.hold_inlier_margin <= 1
                or not 1 <= self.max_anchors <= MAX_ANCHORS):
            raise ValueError("invalid OBB temporal policy")


@dataclass(frozen=True)
class ObbEstimate:
    center: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]  # x,y,z,w
    dimensions: tuple[float, float, float]
    raw_yaw: float | None
    orientation_held: bool
    consensus: float
    inlier_fraction: float
    angular_rms: float
    supported_points: int
    reliable_normals: int
    horizontal_normals: int
    patches: int
    capture_count: int
    geometry_stamp: float
    geometry_digest: str
    anchors: tuple[int, ...]
    anchors_complete: bool
    context: ObbContext

    def __post_init__(self):
        if (len(self.center) != 3 or len(self.quaternion) != 4 or len(self.dimensions) != 3
                or not np.isfinite([*self.center,*self.quaternion,*self.dimensions,self.geometry_stamp,
                                    self.consensus,self.inlier_fraction,self.angular_rms]).all()
                or any(v <= 0 for v in self.dimensions)
                or abs(np.linalg.norm(self.quaternion)-1.) > 1e-6
                or self.raw_yaw is not None and not math.isfinite(self.raw_yaw)
                or not 0 <= self.consensus <= 1 or not 0 <= self.inlier_fraction <= 1
                or not 0 <= self.angular_rms <= math.pi/4.+1e-8
                or any(type(v) is not int or v < 0 for v in (
                    self.supported_points,self.reliable_normals,self.horizontal_normals,
                    self.patches,self.capture_count))
                or not self.horizontal_normals <= self.reliable_normals <= self.supported_points
                or self.patches > self.horizontal_normals or self.capture_count > self.supported_points
                or not isinstance(self.geometry_digest,str) or len(self.geometry_digest) != 32
                or any(c not in "0123456789abcdef" for c in self.geometry_digest)
                or len(self.anchors) > MAX_ANCHORS or tuple(sorted(set(self.anchors))) != self.anchors
                or any(type(v) is not int or v < 0 for v in self.anchors)
                or len(self.anchors) > self.capture_count
                or self.anchors_complete and (not self.anchors or len(self.anchors) != self.capture_count)
                or type(self.anchors_complete) is not bool or type(self.orientation_held) is not bool
                or not isinstance(self.context,ObbContext)):
            raise ValueError("invalid persistent OBB estimate")

    @property
    def yaw(self):
        # Corrected historical poses may include roll/pitch. They are never
        # fed back as a gravity-aligned current orientation in that case.
        x,y,z,w = self.quaternion
        if abs(x) > 1e-8 or abs(y) > 1e-8:
            return None
        return _wrap(2.*math.atan2(z,w),2.*math.pi)


@dataclass(frozen=True)
class ObbState:
    generation: int = 0
    phase: ObbPhase = ObbPhase.INVALID
    reason: str = "unfitted"
    estimate: ObbEstimate | None = None  # last accepted; can be historical
    candidate: ObbEstimate | None = None
    pending_hits: int = 0
    last_event_stamp: float | None = None
    last_event_capture: int = -1
    # Last accepted estimate must not be drawn in this frame if its anchor
    # correction is inconsistent or belongs to a disconnected graph.
    placement_valid: bool = False

    def __post_init__(self):
        if (type(self.generation) is not int or self.generation < 0
                or not isinstance(self.phase,ObbPhase) or not isinstance(self.reason,str) or not self.reason
                or self.estimate is not None and not isinstance(self.estimate,ObbEstimate)
                or self.candidate is not None and not isinstance(self.candidate,ObbEstimate)
                or type(self.pending_hits) is not int or not 0 <= self.pending_hits <= 32
                or self.last_event_stamp is not None and not math.isfinite(self.last_event_stamp)
                or type(self.last_event_capture) is not int or self.last_event_capture < -1
                or type(self.placement_valid) is not bool
                or self.placement_valid and self.estimate is None
                or self.phase in (ObbPhase.CURRENT,ObbPhase.RETAINED) and (
                    not self.placement_valid or self.estimate is None or self.estimate.yaw is None)
                or self.phase == ObbPhase.PROVISIONAL and self.candidate is None
                or self.phase != ObbPhase.PROVISIONAL and (self.candidate is not None or self.pending_hits)
                or self.phase == ObbPhase.HISTORICAL and (self.estimate is None or not self.placement_valid)
                or self.phase == ObbPhase.UNPLACED and (self.placement_valid or self.estimate is None)
                or self.phase == ObbPhase.INVALID and self.estimate is not None):
            raise ValueError("invalid persistent OBB state")


def _wrap(angle, period):
    return (angle+period/2.) % period-period/2.


def axis_difference(a,b):
    return abs(_wrap(a-b,math.pi/2.))


def _advance(old, proposed):
    base = old or ObbState()
    proposed = replace(proposed,generation=base.generation)
    return base if proposed == base else replace(proposed,generation=base.generation+1)


def state_record(state):
    return {"version":OBB_STATE_VERSION,**asdict(state)}


def state_from_record(record):
    """Validate an optional extension before the existing map transaction commits."""
    try:
        data = dict(record)
        if type(data.pop("version")) is not int or record["version"] != OBB_STATE_VERSION:
            raise ValueError("unsupported OBB state version")
        for field in ("estimate","candidate"):
            if data.get(field) is not None:
                est = dict(data[field])
                est["context"] = ObbContext(**est["context"])
                for name in ("center","quaternion","dimensions","anchors"):
                    est[name] = tuple(est[name])
                data[field] = ObbEstimate(**est)
        data["phase"] = ObbPhase(data["phase"])
        return ObbState(**data)
    except (KeyError,TypeError,ValueError,OverflowError) as exc:
        raise ValueError(f"malformed persistent OBB state: {exc}") from exc


def context_compatible(state, context):
    """Check only estimates actually placed in the active frame/graph."""
    if state is None:
        return True
    return all(e is None or (
        e.context.world_frame == context.world_frame and
        e.context.graph_id == context.graph_id and
        e.context.graph_revision <= context.graph_revision)
        for e in (state.estimate if state.placement_valid else None,state.candidate))


def used_anchors(state):
    if state is None:
        return ()
    return tuple(a for estimate in (state.estimate,state.candidate) if estimate is not None
                 for a in estimate.anchors)


def historical(state, reason):
    if state is None:
        return None
    phase = ObbPhase.HISTORICAL if state.estimate is not None and state.placement_valid else (
        ObbPhase.UNPLACED if state.estimate is not None else ObbPhase.INVALID)
    return _advance(state,replace(state,phase=phase,reason=reason,candidate=None,pending_hits=0))


def transferred(old, source, reason):
    state = historical(source if source is not None else old,reason)
    if state is not None and old is not None:
        state = replace(state,generation=max(state.generation,old.generation+1))
    return state


def clear_provenance(state):
    if state is None:
        return None
    est = None if state.estimate is None else replace(state.estimate,anchors=(),anchors_complete=False)
    return _advance(state,replace(state,phase=ObbPhase.UNPLACED if est else ObbPhase.INVALID,
         reason="graph_epoch_reset",estimate=est,candidate=None,pending_hits=0,placement_valid=False,
         last_event_stamp=None,last_event_capture=-1))


def invalidate_context(state):
    # Unlike an explicit clock reset, a graph-context mismatch must not
    # allow the last accepted stamp/capture to count again.
    return replace(clear_provenance(state),last_event_stamp=state.last_event_stamp,
                   last_event_capture=state.last_event_capture)


def shift_stamps(state, offset):
    if state is None or offset == 0:
        return state

    def shift(est):
        return None if est is None else replace(est,geometry_stamp=est.geometry_stamp+offset)
    return _advance(state,replace(state,estimate=shift(state.estimate),candidate=shift(state.candidate),
        last_event_stamp=None if state.last_event_stamp is None else state.last_event_stamp+offset))


def _canonical_quaternion(q):
    q = np.asarray(q,dtype=np.float64)
    if q[3] < 0. or (q[3] == 0. and tuple(q[:3]) < tuple(-q[:3])):
        q = -q
    return tuple(float(v) for v in q)


def _align_fit(fit, prior):
    """Choose an equivalent quarter-turn frame, swapping local dimensions."""
    if prior is None:
        return fit
    delta = (_wrap(prior,2.*math.pi)-fit.yaw)/(math.pi/2.)
    shift = int(math.copysign(math.floor(abs(delta)+.5),delta))
    dims = fit.dimensions[[1,0,2]] if shift % 2 else fit.dimensions
    return replace(fit,yaw=_wrap(fit.yaw+shift*math.pi/2.,2.*math.pi),dimensions=dims)


def _estimate(obj, object_map, fit, context, temporal, normal_policy, prior=None, allow_hold=False):
    points,indices = object_map._box_points(obj,with_indices=True)
    points = np.ascontiguousarray(points,dtype=np.float64)
    fit = _align_fit(fit,prior)
    raw_yaw = fit.yaw
    held = False
    if (allow_hold and prior is not None and axis_difference(fit.yaw,prior) <= math.radians(temporal.deadband_deg)
            and fit.inlier_fraction >= normal_policy.min_inlier_fraction+temporal.hold_inlier_margin
            and fit.angular_rms+axis_difference(fit.yaw,prior) <= math.radians(normal_policy.angular_tolerance_deg)):
        # Retain only an orientation convention; never low-pass world
        # extents or keep a box from an earlier body. Refit measured bounds.
        center,dimensions = bounds_at_yaw(points,object_map.voxel_size,object_map.bbox_trim_percentile,prior)
        fit = replace(fit,yaw=prior,center=center,dimensions=dimensions)
        held = axis_difference(raw_yaw,prior) > 1e-12
    capture = obj.point_capture
    anchors = np.empty(0,np.int64)
    complete = False
    if len(capture) == len(obj.points_world):
        anchors = capture if indices is None else capture[indices]
        complete = bool(len(anchors) and np.all(anchors >= 0))
    distinct = tuple(int(v) for v in np.unique(anchors[anchors >= 0]))
    count = len(distinct)
    if count > temporal.max_anchors:
        distinct = ()
        complete = False
    h = hashlib.blake2b(digest_size=16);h.update(points);h.update(np.ascontiguousarray(anchors,dtype=np.int64))
    return ObbEstimate(tuple(map(float,fit.center)),_canonical_quaternion(
        [0.,0.,math.sin(fit.yaw/2.),math.cos(fit.yaw/2.)]),tuple(map(float,fit.dimensions)),raw_yaw,held,
        float(fit.consensus),float(fit.inlier_fraction),float(fit.angular_rms),int(fit.supported_points),
        int(fit.reliable_normals),int(fit.horizontal_normals),int(fit.patches),count,float(obj.geometry_stamp),
        h.hexdigest(),distinct,complete,context)


def _raw_fit(obj, object_map, policy):
    # Fresh temporary cache for a staged correction; no mutation of live
    # scratch if another object correction subsequently fails.
    return OrientedBoxCache(policy).evaluate(object_map,[obj]).get(obj.instance_id)


class PersistentObbTracker:
    """Optional per-frame state transition over existing object identities."""
    def __init__(self, normal_policy=ObbPolicy(), temporal_policy=ObbTemporalPolicy(),
                 context=ObbContext()):
        self.normal_policy = normal_policy
        self.temporal_policy = temporal_policy
        self.context = context
        self.cache = OrientedBoxCache(normal_policy)
        self.last_metrics = {}

    def clear(self):
        self.cache.clear()
        self.last_metrics = {}

    def update(self, object_map, stamp, capture_id):
        """Commit only after the AABB frame's identity/lifecycle decisions."""
        start = time.perf_counter()
        objects = list(object_map.objects.values())
        fits = self.cache.evaluate(object_map,objects)
        staged = []
        errors = 0
        for obj in objects:
            old = obj.obb_state
            fit = fits.get(obj.instance_id)
            if old is None and fit is None:
                continue
            try:
                state = self._transition(obj,object_map,fit,stamp,capture_id)
            except (ValueError,TypeError,ArithmeticError):
                state = historical(old,"fit_error")
                errors += 1
            staged.append((obj,state))
        for obj,state in staged:
            obj.obb_state = state
        self.last_metrics = {**self.cache.last_metrics,
            "transition_ms":(time.perf_counter()-start)*1000.-self.cache.last_metrics.get("total_ms",0.),
            "total_ms":(time.perf_counter()-start)*1000.,"errors":errors}
        for phase in ObbPhase:
            self.last_metrics[phase.value] = sum(obj.obb_state is not None and obj.obb_state.phase == phase for obj in objects)

    def _transition(self,obj,m,fit,stamp,capture_id):
        old = obj.obb_state
        state = old or ObbState()
        if not context_compatible(state,self.context):
            state = invalidate_context(state)
        # Only the accepted 3D measurement timestamp advances confirmation.
        # A held mask, geometry-only callback, timer, or correction cannot.
        fresh = (obj.geometry_stamp is not None and obj.geometry_stamp == stamp
               and (state.last_event_stamp is None or stamp > state.last_event_stamp)
               and (capture_id < 0 or capture_id > state.last_event_capture))
        if fresh:
            state = replace(state,last_event_stamp=stamp,
                last_event_capture=max(state.last_event_capture,int(capture_id)))
        # Disconnected history and restored geometry must not render a candidate
        # in the new frame before a new independent accepted measurement.
        if not fresh and (state.phase == ObbPhase.UNPLACED or
                state.reason in ("restored_requires_measurement","graph_epoch_reset")):
            return _advance(old,state)
        if fit is None or not fit.valid or obj.geometry_stamp is None:
            reason = (("disappeared" if obj.status == ObjectStatus.DISAPPEARED else "geometry_untrusted")
                      if fit is None else fit.status.name.lower())
            return _advance(old,historical(state,reason))
        dynamic = m.is_dynamic(obj)
        if dynamic and not fresh:
            if state.phase in (ObbPhase.CURRENT,ObbPhase.RETAINED) and state.placement_valid:
                est = _estimate(obj,m,fit,self.context,self.temporal_policy,self.normal_policy)
                return _advance(old,replace(state,phase=ObbPhase.RETAINED,reason="dynamic_last_measurement",
                    estimate=est,candidate=None,pending_hits=0,placement_valid=True))
            return _advance(old,historical(state,"dynamic_without_fresh_geometry"))
        confirmed = state.estimate if (state.phase in (ObbPhase.CURRENT,ObbPhase.RETAINED)
                   and state.placement_valid) else None
        prior = None if confirmed is None else confirmed.yaw
        phase = ObbPhase.CURRENT if obj.status == ObjectStatus.ACTIVE else ObbPhase.RETAINED
        if dynamic or (prior is not None and axis_difference(fit.yaw,prior) <= math.radians(self.temporal_policy.switch_angle_deg)):
            est = _estimate(obj,m,fit,self.context,self.temporal_policy,self.normal_policy,
                          prior=None if dynamic else prior,allow_hold=not dynamic)
            return _advance(old,replace(state,phase=phase,reason="observed_fit" if fresh else "retained_fit",
                estimate=est,candidate=None,pending_hits=0,placement_valid=True))
        # First orientation, weak-fit recovery, or a substantially different
        # direction: reconfirm using independent geometry observations.
        pending = state.candidate
        compatible = pending is not None and pending.yaw is not None and (
            axis_difference(fit.yaw,pending.yaw) <= math.radians(self.temporal_policy.confirm_angle_deg))
        hits = (state.pending_hits if compatible else 0)+int(fresh)
        reference = pending.yaw if compatible else prior
        est = _estimate(obj,m,fit,self.context,self.temporal_policy,self.normal_policy,prior=reference)
        if hits >= self.temporal_policy.confirm_hits:
            return _advance(old,replace(state,phase=phase,reason="confirmed_direction",estimate=est,
                candidate=None,pending_hits=0,placement_valid=True))
        return _advance(old,replace(state,phase=ObbPhase.PROVISIONAL,reason="awaiting_independent_geometry",
            candidate=est,pending_hits=hits))


def _correct_estimate(est,deltas,context):
    """Exact coherent rigid correction, or no defensible historical placement."""
    if est is None:
        return None,False
    if (context.graph_id != est.context.graph_id or context.world_frame != est.context.world_frame
            or context.graph_revision < est.context.graph_revision):
        return est,False
    if not deltas:
        return est,True
    if not est.anchors_complete:
        return est,False
    affected = any(i in deltas for i in est.anchors)
    if not affected:
        return est,True
    identity = np.eye(4)
    transforms = [np.asarray(deltas.get(i,identity)) for i in est.anchors]
    first = transforms[0]
    if any(not np.array_equal(t,first) for t in transforms[1:]):
        return est,False
    r = Rotation.from_matrix(first[:3,:3])*Rotation.from_quat(est.quaternion)
    center = first[:3,:3]@est.center+first[:3,3]
    # Keep full orientation for historical geometry; never rebox successive
    # corrected corners or collapse an arbitrary tilt to yaw.
    return replace(est,center=tuple(map(float,center)),quaternion=_canonical_quaternion(r.as_quat()),
                   raw_yaw=None,orientation_held=False,context=context),True


def stage_correction(obj, corrected_obj, object_map, moved, deltas, context, tracker):
    """Stage one object's OBB correction before any map object commits."""
    old = obj.obb_state
    if old is None:
        return old
    if not context_compatible(old,context):
        return invalidate_context(old)
    if not deltas:
        return old
    touched = moved or any(a in deltas for a in used_anchors(old)) or any(
        e is not None and not e.anchors_complete for e in (old.estimate,old.candidate))
    if not touched:
        return old
    est,placed = _correct_estimate(old.estimate,deltas,context)
    placed = placed and old.placement_valid
    # Already-confirmed, retained measured geometry may be re-fit in the
    # corrected map frame without counting a new measurement. If anchors
    # deform nonuniformly, refit from the individually corrected points.
    if (tracker is not None and old.phase in (ObbPhase.CURRENT,ObbPhase.RETAINED)
            and len(corrected_obj.point_capture) == len(corrected_obj.points_world)
            and np.all(corrected_obj.point_capture >= 0)
            and old.estimate is not None
            and old.estimate.context.graph_id == context.graph_id
            and old.estimate.context.world_frame == context.world_frame
            and context.graph_revision >= old.estimate.context.graph_revision):
        try:
            fit = _raw_fit(corrected_obj,object_map,tracker.normal_policy)
            if fit is not None and fit.valid:
                updated = _estimate(corrected_obj,object_map,fit,context,tracker.temporal_policy,
                                  tracker.normal_policy,prior=est.yaw if placed and est else None)
                return _advance(old,replace(old,estimate=updated,candidate=None,pending_hits=0,
                    placement_valid=True,reason="corrected_measured_refit"))
        except (ValueError,TypeError,ArithmeticError):
            pass
    if est is not None and not placed:
        est = replace(est,anchors=(),anchors_complete=False)
    base = replace(old,estimate=est,candidate=None,pending_hits=0,placement_valid=placed,
                 phase=ObbPhase.HISTORICAL if placed else ObbPhase.UNPLACED if est else ObbPhase.INVALID,
                 reason="corrected_historical" if placed else "correction_unplaced")
    return _advance(old,base)
