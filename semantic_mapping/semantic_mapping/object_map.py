"""The global instance-level map M_t (Sec. III-IV).

Owns the object registry, point fusion/voxelization, and the lifecycle
transitions (tentative -> active -> occluded -> disappeared) that combine
the geometric-consistency and semantic-fusion evidence into a single
object-level status.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from semantic_mapping import geometric_consistency as gc, native, object_records, persistent_obb
from semantic_mapping.association import DEFAULT_LABEL_MIN_MASS, beliefs_compatible
from semantic_mapping import semantic_fusion as sf
from semantic_mapping.appearance import cosine_similarity, update_running_embedding
from semantic_mapping.geometry_utils import (
    bbox3d_from_points, dominant_spatial_component, exceeds_size_limit, invert_se3, iou_3d, overlap_3d, pack_voxel_keys, project_points,
)
from semantic_mapping.tracking import TrackKalmanState, init_track
from semantic_mapping.types import Detection2D, ObjectInstance, ObjectStatus

_STATUS_RANK = {
    ObjectStatus.DISAPPEARED: 0,
    ObjectStatus.TENTATIVE: 1,
    ObjectStatus.UNLOCALIZED: 1,
    ObjectStatus.OCCLUDED: 2,
    ObjectStatus.ACTIVE: 3,
}

# Use NumPy's inverse-sensor and membership arithmetic to make the native
# transition's scalar steps exactly those of the reference ufuncs.
_OCCUPANCY_STEPS = tuple(float(v) for v in gc.logit(np.array([.9, .1, .5])))
_MEMBERSHIP_STEPS = (float(np.log(.8 / (1. - .8))), float(np.log(.3 / (1. - .3))))

MATCH_HISTORY = 64
"""Match stamps an instance keeps (ObjectInstance.match_stamps)."""


def _recent_matches(stamps) -> list[float]:
    return sorted(set(stamps))[-MATCH_HISTORY:]


def _take_turns(older: ObjectInstance, younger: ObjectInstance, min_frames: int) -> bool:
    """Whether both were detected since ``younger`` appeared, never in the same frame, over ``min_frames`` frames."""
    since = younger.first_seen_stamp
    if older.latest_stamp == younger.latest_stamp or older.latest_stamp < since:
        return False  # detected together last time, or the older one not since (the common cases, checked first)
    a = {s for s in older.match_stamps if s >= since}
    b = {s for s in younger.match_stamps if s >= since}
    return bool(a) and bool(b) and not (a & b) and len(a) + len(b) >= min_frames


def voxel_downsample_indices(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Indices (ascending) of one representative point per occupied voxel.

    Returning indices rather than points lets callers subset any per-point
    arrays (log-odds, membership) in lockstep, instead of relying on ordering
    assumptions. The three voxel coordinates are packed into one int64
    (``pack_voxel_keys``) so the de-duplication is a 1-D unique: row-wise
    ``np.unique(axis=0)`` was the single largest cost of the whole pipeline
    (doc/audit-2026-09.md, P2) and the packed key gives the same result about
    nine times faster. Coordinates outside the packable range fall back to the
    row-wise form.
    """
    if points.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    kernels = native.object_kernels
    if kernels is not None and hasattr(kernels,"object_voxel_indices") and points.dtype == np.float64:
        try:
            return kernels.object_voxel_indices(points,voxel_size)
        except ValueError:
            pass
    keys = np.floor(points / voxel_size).astype(np.int64)
    packed = pack_voxel_keys(keys)
    if packed is not None:
        _unique_keys, first_indices = np.unique(packed, return_index=True)
    else:
        _unique_keys, first_indices = np.unique(keys, axis=0, return_index=True)
    return np.sort(first_indices)


_MIN_SUPPORTED_POINTS = 3
"""Fewest supported points a support-based box is computed from; fewer fall back to all points."""

_MIN_CHECKED_POINTS = 5
"""Fewest points the depth must confirm or see through in a frame for that frame to count for or against
an undetected instance being there (ObjectMap._count_seen_through)."""

_MIN_VIEW_POINTS = 20
"""Fewest points of the other instances in view the depth must check for the frame's agreement with the
map to count (ObjectMap._view_agreement)."""

_MIN_CONCLUSIVE_SHARE = 0.1
"""Least share of an instance's points a seen-through frame must check to retire it at once
(ObjectMap._count_seen_through). A sliver at the image border, whose pixels depth filling can cover with
the background behind it, is not a view of the object."""


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Deduplicate points onto a voxel grid, keeping the map's point budget bounded."""
    return points[voxel_downsample_indices(points, voxel_size)]


def _inside_detection(pixels: np.ndarray, detection: Detection2D, margin_px: float) -> np.ndarray:
    """Which projected pixels fall inside the detection's mask (or box, if no mask)."""
    inside = np.zeros(pixels.shape[0], dtype=bool)
    valid = (pixels[:, 0] >= 0) & (pixels[:, 1] >= 0)
    if detection.mask is not None:
        h, w = detection.mask.shape
        ok = valid & (pixels[:, 0] < w) & (pixels[:, 1] < h)
        inside[ok] = detection.mask[pixels[ok, 1], pixels[ok, 0]]
    else:
        x1, y1, x2, y2 = detection.bbox
        inside = valid & (pixels[:, 0] >= x1 - margin_px) & (pixels[:, 0] <= x2 + margin_px) \
            & (pixels[:, 1] >= y1 - margin_px) & (pixels[:, 1] <= y2 + margin_px)
    return inside


class ObjectMap:
    """Container for the global map M_t and its update rules."""

    def __init__(
        self,
        voxel_size: float = 0.05,
        tau_eps: float = 0.15,
        max_points_per_object: int = 5000,
        prune_log_odds: float = -1.5,
        prune_membership: float = -1.5,
        membership_margin_px: float = 2.0,
        active_occupied_fraction: float = 0.6,
        disappeared_occupied_fraction: float = 0.2,
        max_occlusion_frames: int = 30,
        disappeared_seen_through_frames: int = 0,
        min_label_confidence: float = 0.4,
        min_observations_for_confidence_check: int = 5,
        tentative_max_age: int = 10,
        cull_out_of_view: bool = True,
        bbox_trim_percentile: float = 0.0,
        dynamic_geometry_labels: tuple[str, ...] | list[str] = (),
        motion_geometry_labels: tuple[str, ...] | list[str] = (),
        motion_min_displacement_m: float = .35,
        motion_confirm_hits: int = 2,
        motion_stationary_hits: int = 4,
        dynamic_geometry_min_extent_fraction: float = 0.0,
        label_min_mass: float = DEFAULT_LABEL_MIN_MASS,
        prune_min_contradictions: int = 2,
        contradiction_window_px: int = 1,
        reconcile_max_distance_m: float = 10.0,
        reconcile_max_gap_sec: float = 120.0,
        min_geometry_voxels: int = 1,
        min_geometry_hits: int = 1,
        bbox_support_decay_unknown: bool = False,
        existence_require_geometry_absence: bool = False,
        guard_scene_inconsistency: bool = True,
        merge_coobserved_min_shared: float = .6,
        bbox_min_support: int = 1,
        bbox_support_radius_m: float = 0.0,
        size_limits: dict[str, tuple[float, ...]] | None = None,
        bbox_support_miss: float = 0.0,
        bbox_support_cull_at: float = 0.0,
        bbox_support_max: float = 0.0,
        existence_hit_gain: float = 0.0,
        existence_miss_penalty: float = 1.0,
        existence_cull_log_odds: float = -3.0,
        existence_max_log_odds: float = 6.0,
        geometric_consistency: bool = True,
        semantic_fusion: bool = True,
        geometry_cluster_voxel_m: float = 0.0,
        geometry_cluster_exempt_labels: tuple[str, ...] | list[str] = (),
    ) -> None:
        self.voxel_size = voxel_size
        self.tau_eps = tau_eps
        self.max_points_per_object = max_points_per_object
        self.prune_log_odds = prune_log_odds
        self.prune_membership = prune_membership
        self.membership_margin_px = membership_margin_px
        self.active_occupied_fraction = active_occupied_fraction
        self.disappeared_occupied_fraction = disappeared_occupied_fraction
        self.max_occlusion_frames = max_occlusion_frames
        self.disappeared_seen_through_frames = disappeared_seen_through_frames
        """Retire an undetected instance after this many frames in which the part of it the camera could
        check was seen through (ObjectInstance.seen_through_frames); 0 disables."""
        self.min_label_confidence = min_label_confidence
        self.min_observations_for_confidence_check = min_observations_for_confidence_check
        self.tentative_max_age = tentative_max_age
        self.cull_out_of_view = cull_out_of_view
        self.bbox_trim_percentile = bbox_trim_percentile
        self.geometry_cluster_voxel_m = geometry_cluster_voxel_m
        self.geometry_cluster_exempt_labels = frozenset(geometry_cluster_exempt_labels)
        self.dynamic_geometry_labels = frozenset(dynamic_geometry_labels)
        self.motion_geometry_labels = frozenset(motion_geometry_labels)
        self.motion_min_displacement_m = motion_min_displacement_m
        self.motion_confirm_hits = motion_confirm_hits
        self.motion_stationary_hits = motion_stationary_hits
        self.dynamic_geometry_min_extent_fraction = dynamic_geometry_min_extent_fraction
        self.label_min_mass = label_min_mass
        """Belief mass two instances must both give a shared label to merge or reconcile."""
        self.prune_min_contradictions = prune_min_contradictions
        self.contradiction_window_px = contradiction_window_px
        self.reconcile_max_distance_m = reconcile_max_distance_m
        self.reconcile_max_gap_sec = reconcile_max_gap_sec
        """Plausibility gate for reconcile_retired (0 disables either bound)."""
        self.min_geometry_voxels = min_geometry_voxels
        self.min_geometry_hits = min_geometry_hits
        self.bbox_support_decay_unknown = bbox_support_decay_unknown
        self.existence_require_geometry_absence = existence_require_geometry_absence
        self.guard_scene_inconsistency = guard_scene_inconsistency
        self.merge_coobserved_min_shared = merge_coobserved_min_shared
        self.frame_geometry_conflict = False
        self.allow_mask_geometry = True
        self.camera_id = ""
        self.bbox_min_support = bbox_min_support
        """Frames a point must be re-observed in to bound a static instance's box; 1 = off."""
        self.bbox_support_radius_m = bbox_support_radius_m or voxel_size * np.sqrt(3.0)
        self.size_limits = dict(size_limits or {})
        """label -> geometry_utils.parse_size_limits limit."""
        self.bbox_support_miss = bbox_support_miss
        """Support a mapped point loses when a matched frame looked at it (in the
        image, not occluded) and its lifted points did not re-hit it; 0 = support only grows."""
        self.bbox_support_cull_at = bbox_support_cull_at
        """With bbox_support_miss, points whose support falls to this value are removed."""
        self.bbox_support_max = bbox_support_max
        """Cap on per-point support so long-supported regions can still decay; 0 = uncapped."""
        self.existence_hit_gain = existence_hit_gain
        """Existence log-odds gained per matched detection, times its score; 0 = off."""
        self.existence_miss_penalty = existence_miss_penalty
        self.existence_cull_log_odds = existence_cull_log_odds
        self.existence_max_log_odds = existence_max_log_odds
        self.geometric_consistency = geometric_consistency
        """Table V ablation switch: False skips Eq. (7)-(9), so map points are never judged or pruned and
        no object is retired by geometry."""
        self.semantic_fusion = semantic_fusion
        """Table V ablation switch: False replaces Eq. (10) with the latest detection's label and skips the
        per-point mask-membership pruning."""
        self.stats = {"size_rejected_observations": 0, "size_refused_associations": 0, "size_refused_merges": 0,
                      "mask_completions": 0, "ground_contact_completions": 0,
                      "support_culled_points": 0, "existence_culled": 0,
                      "depth_split_matches": 0, "relabel_matches": 0, "unlifted_matches": 0,
                      "alternating_merges": 0, "cluster_rejected_points": 0,
                      "insufficient_geometry": 0, "unlocalized_boxes": 0,
                      "scene_geometry_conflicts": 0, "coobserved_merge_refusals": 0,
                      "motion_promotions": 0, "motion_stationary": 0,
                      "protected_detector_misses": 0}
        """Cumulative counts of size-limit, mask-completion and association decisions (the pipeline counts all
        but merges)."""

        self.objects: dict[int, ObjectInstance] = {}
        self._next_id = 1
        self._prepared_evidence: tuple | None = None

    @property
    def effective_prune_log_odds(self) -> float:
        """``prune_log_odds``, lowered so one contradicting frame cannot prune a
        fresh point (gc.min_contradiction_prune_threshold)."""
        return gc.min_contradiction_prune_threshold(self.prune_log_odds, self.prune_min_contradictions)

    # ----------------------------------------------------------------- points
    def _bbox(self, points: np.ndarray) -> np.ndarray:
        """Axis-aligned box of a voxelized point set, padded by half a voxel per
        side: each stored point stands for its whole cell, and a surface seen
        from one side would otherwise be a zero-volume slab."""
        pad = self.voxel_size / 2.0
        return bbox3d_from_points(points, self.bbox_trim_percentile) + np.array([-pad, -pad, -pad, pad, pad, pad])

    def validated_measurement(self, points: np.ndarray) -> np.ndarray:
        """A mask can track in 2D without authorizing a 3D map update."""
        if not len(points):
            return points
        enough = len(points) >= self.min_geometry_voxels
        if enough and self.min_geometry_voxels > 1:
            kernels = native.object_kernels
            native_distinct = None
            if kernels is not None and hasattr(kernels,"object_has_distinct_voxels") and points.dtype == np.float64:
                try:
                    native_distinct = kernels.object_has_distinct_voxels(points,self.voxel_size,self.min_geometry_voxels)
                except ValueError:
                    pass
            enough = (native_distinct if native_distinct is not None else
                      len(voxel_downsample_indices(points,self.voxel_size)) >= self.min_geometry_voxels)
        if not enough:
            self.stats["insufficient_geometry"] += 1
            return np.zeros((0, 3), dtype=np.float64)
        return points

    def has_measured_geometry(self, instance: ObjectInstance) -> bool:
        return len(instance.points_world) >= self.min_geometry_voxels

    def has_trusted_geometry(self, instance: ObjectInstance) -> bool:
        return self.has_measured_geometry(instance) and instance.geometry_hits >= self.min_geometry_hits

    def _lose_geometry(self, instance: ObjectInstance) -> None:
        """Retain historical bounds and identity, revoke current measured placement."""
        if instance.status != ObjectStatus.UNLOCALIZED:
            self.stats["unlocalized_boxes"] += 1
        instance.status = ObjectStatus.UNLOCALIZED if instance.geometry_stamp is not None else ObjectStatus.TENTATIVE
        instance.obb_state = persistent_obb.historical(instance.obb_state,"geometry_untrusted")
        instance.geometry_hits = 0
        instance.geometry_match_stamps = []
        instance.motion_tracks.clear()

    def is_dynamic(self, instance: ObjectInstance, label: str | None = None) -> bool:
        return (label or instance.label) in self.dynamic_geometry_labels or instance.is_moving

    def _update_measured_motion(self, instance, points, label, stamp):
        """Same-camera horizontal displacement with repeated directional evidence.

        Different cameras observe different faces; cross-camera centroid
        differences must not classify a parked vehicle as moving. A pose
        correction clears these transient references.
        """
        if label not in self.motion_geometry_labels or not len(points):
            return
        stream = self.camera_id
        box = bbox3d_from_points(points, self.bbox_trim_percentile)
        center = (box[:2] + box[3:5]) / 2.
        previous = instance.motion_tracks.get(stream)
        votes = still = 0
        step = np.zeros(2)
        if previous is not None and 0 < stamp - previous[0] <= 3.0:
            step = center - previous[1]
            distance = np.linalg.norm(step)
            old_step = previous[2]
            if distance >= self.motion_min_displacement_m:
                aligned = np.dot(step, old_step) > .5 * distance * np.linalg.norm(old_step)
                votes = previous[3] + 1 if aligned else 1
            elif distance <= .4 * self.motion_min_displacement_m:
                still = previous[4] + 1
        instance.motion_tracks[stream] = (stamp, center, step, votes, still)
        if not instance.is_moving and votes >= self.motion_confirm_hits:
            instance.is_moving = True
            self.stats["motion_promotions"] += 1
        elif instance.is_moving and still >= self.motion_stationary_hits:
            instance.is_moving = False
            self.stats["motion_stationary"] += 1

    @property
    def tracks_support(self) -> bool:
        return self.bbox_min_support > 1

    @staticmethod
    def _support(instance: ObjectInstance) -> np.ndarray:
        """Per-point support aligned with the points; points without a record count once."""
        if instance.point_support.shape[0] != instance.points_world.shape[0]:
            instance.point_support = np.ones(instance.points_world.shape[0])
        return instance.point_support

    def _instance_bbox(self, instance: ObjectInstance) -> np.ndarray:
        """Reported box: with support tracking, a static instance that has been
        detected ``bbox_min_support`` times is bounded by the points re-observed
        in at least that many frames, so unconfirmed outliers (ground, background
        caught in one mask) stop inflating it and the box shrinks once they are
        not re-supported. Young instances, moving classes, and instances with
        too few supported points use all points."""
        return self._bbox(self._box_points(instance))

    def _box_points(self, instance: ObjectInstance, *, with_indices: bool = False):
        """Existing box support policy; optional read-only aligned selection.

        The shadow fit must not normalize or otherwise mutate authoritative
        object records. None indices denote the whole original array.
        """
        points = instance.points_world
        indices = None
        if (self.tracks_support and instance.hits >= self.bbox_min_support
                and not self.is_dynamic(instance)):
            support = (instance.point_support if len(instance.point_support) == len(points) else np.ones(len(points))) \
                if with_indices else self._support(instance)
            supported = support >= self.bbox_min_support
            if np.count_nonzero(supported) >= _MIN_SUPPORTED_POINTS:
                if with_indices:
                    indices = np.flatnonzero(supported)
                points = points[supported]
        if self.geometry_cluster_voxel_m > 0 and instance.label not in self.geometry_cluster_exempt_labels:
            component = dominant_spatial_component(points, self.geometry_cluster_voxel_m)
            if with_indices:
                indices = np.flatnonzero(component) if indices is None else indices[component]
            points = points[component]
        return (points, indices) if with_indices else points

    def _reinforce_support(
        self,
        instance: ObjectInstance,
        new_points_world: np.ndarray,
        K: np.ndarray | None = None,
        T_world_from_cam: np.ndarray | None = None,
        depth_image: np.ndarray | None = None,
    ) -> None:
        """Count this frame for every mapped point that one of its lifted points lies near.

        With ``bbox_support_miss``, a point this frame looked at but did not
        re-hit loses support, so the box trims regions later observations no
        longer confirm; support stays two-sided evidence, not a hit counter.
        "Looked at" means it projects inside the image in front of the camera
        and the depth does not show a nearer surface on its pixel (occluded
        points and points outside a truncated view keep their support).
        """
        if not self.tracks_support or not len(new_points_world) or not len(instance.points_world):
            return
        kernels = native.object_kernels
        hit = None
        if (kernels is not None and hasattr(kernels,"object_radius_hits")
                and new_points_world.dtype == instance.points_world.dtype == np.float64):
            try:
                hit = kernels.object_radius_hits(new_points_world,instance.points_world,self.bbox_support_radius_m)
            except ValueError:
                pass
        if hit is None:
            distances, _ = cKDTree(new_points_world).query(
                instance.points_world, distance_upper_bound=self.bbox_support_radius_m)
            hit = distances <= self.bbox_support_radius_m
        state = object_records.current(instance)
        seen = None
        if self.bbox_support_miss > 0 and K is not None and T_world_from_cam is not None and depth_image is not None:
            pixels, depths = project_points(K, invert_se3(T_world_from_cam), instance.points_world)
            h, w = depth_image.shape[:2]
            seen = (depths > 0) & (pixels[:, 0] >= 0) & (pixels[:, 1] >= 0) & (pixels[:, 0] < w) & (pixels[:, 1] < h)
            states, _, _ = gc.project_and_classify(K, T_world_from_cam, depth_image, instance.points_world,
                                                   self.tau_eps, self.contradiction_window_px)
            if self.bbox_support_decay_unknown:
                seen &= states != gc.GeometricState.UNOBSERVABLE
            else:
                seen &= (states == gc.GeometricState.OBSERVABLE) | (states == gc.GeometricState.DISAPPEARED)
        if state is not None:
            next_state, removed = state.reinforce(hit, seen, self.bbox_support_miss,
                                                  self.bbox_support_max, self.bbox_support_cull_at)
            object_records.commit(instance, object_records.stage(instance, next_state))
            if removed:
                self.stats["support_culled_points"] += removed
                self._refresh_bbox(instance)
            return
        support = self._support(instance) + hit
        if seen is not None:
            support = support - self.bbox_support_miss * (seen & ~hit)
        if self.bbox_support_max > 0:
            support = np.minimum(support, self.bbox_support_max)
        instance.point_support = support
        if self.bbox_support_miss > 0:
            keep = support > self.bbox_support_cull_at
            if not keep.all():
                self.stats["support_culled_points"] += int(np.count_nonzero(~keep))
                self._subset_points(instance, keep)

    def growth_exceeds_limit(self, instance: ObjectInstance, bbox3d: np.ndarray, labels=()) -> bool:
        """Whether adding ``bbox3d`` (unpadded) would grow ``instance`` past a size
        limit of its label or of ``labels``. An instance with no geometry, or one
        the addition does not grow, is never refused."""
        limits = [self.size_limits[label] for label in {instance.label, *labels} if label in self.size_limits]
        if not limits or not len(instance.points_world):
            return False
        pad = self.voxel_size / 2.0
        box = np.asarray(bbox3d, dtype=np.float64) + np.array([-pad, -pad, -pad, pad, pad, pad])
        union = np.concatenate([np.minimum(instance.bbox3d[:3], box[:3]), np.maximum(instance.bbox3d[3:], box[3:])])
        if np.all(union == instance.bbox3d):
            return False
        return any(exceeds_size_limit(union, limit) for limit in limits)

    @property
    def tracks_existence(self) -> bool:
        return self.existence_hit_gain > 0

    def _raise_existence(self, instance: ObjectInstance, score: float) -> None:
        if self.tracks_existence:
            instance.existence_log_odds = min(
                instance.existence_log_odds + self.existence_hit_gain * float(score), self.existence_max_log_odds)

    capture_id = -1

    @staticmethod
    def _captures(instance: ObjectInstance) -> np.ndarray:
        n = len(instance.points_world)
        return (instance.point_capture if len(instance.point_capture) == n
                else np.full(n, -1, dtype=np.int64))

    @staticmethod
    def _trajectory_captures(instance: ObjectInstance) -> list[int]:
        return (instance.trajectory_capture if len(instance.trajectory_capture) == len(instance.trajectory)
                else [-1] * len(instance.trajectory))

    def _subset_points(self, instance: ObjectInstance, keep: np.ndarray) -> None:
        state = object_records.current(instance)
        if state is not None and (self.tracks_support or not len(instance.point_support)):
            indices = keep
            if keep.dtype == bool and keep.shape == (state.size,):
                indices = np.flatnonzero(keep)
            if indices.dtype.kind in "iu" and indices.ndim == 1:
                try:
                    next_state = state.subset(indices, self.tracks_support)
                except ValueError:
                    pass
                else:
                    object_records.commit(instance, object_records.stage(instance, next_state))
                    self._refresh_bbox(instance)
                    return
        if self.tracks_support:
            instance.point_support = self._support(instance)[keep]
        instance.point_capture = self._captures(instance)[keep]
        instance.points_world = instance.points_world[keep]
        instance.point_log_odds = instance.point_log_odds[keep]
        instance.point_membership = instance.point_membership[keep]
        object_records.adopt(instance)
        self._refresh_bbox(instance)

    def _refresh_bbox(self, instance: ObjectInstance) -> None:
        if self.has_measured_geometry(instance):
            instance.bbox3d = self._instance_bbox(instance)
            instance.box_corners = None
            instance.box_capture = int(instance.point_capture.max(initial=-1))

    def _native_fuse_points(self, instance, incoming) -> bool:
        """Stage unique aligned records without concatenating rejected duplicates."""
        state = object_records.current(instance)
        if (state is not None and incoming.dtype == np.float64
                and (self.tracks_support or not len(instance.point_support))):
            try:
                staged = state.fuse(incoming, self.voxel_size, self.capture_id, self.tracks_support)
            except ValueError:
                pass
            else:
                staged = self._cap_native_state(instance, staged)
                object_records.commit(instance, object_records.stage(instance, staged))
                self._refresh_bbox(instance)
                return True
        kernels = native.object_kernels
        if kernels is None or not hasattr(kernels,"fuse_object_records"):
            return False
        support = self._support(instance) if self.tracks_support else np.empty(0)
        captures = self._captures(instance)
        if (any(a.dtype != np.float64 for a in (instance.points_world,incoming,
                instance.point_log_odds,instance.point_membership,support)) or captures.dtype != np.int64):
            return False
        try:
            points,odds,member,counts,anchors,existing = kernels.fuse_object_records(
                instance.points_world,instance.point_log_odds,instance.point_membership,
                support,captures,incoming,self.voxel_size,self.capture_id,self.tracks_support)
        except ValueError:
            return False
        if len(points) > self.max_points_per_object:
            keep = self._cap_record_indices(instance.instance_id,np.arange(len(points),dtype=np.int64),
                odds,member,counts if self.tracks_support else None,existing)
            points,odds,member,anchors = points[keep],odds[keep],member[keep],anchors[keep]
            if self.tracks_support:
                counts = counts[keep]
        instance.points_world,instance.point_log_odds,instance.point_membership = points,odds,member
        instance.point_capture = anchors
        if self.tracks_support:
            instance.point_support = counts
        object_records.adopt(instance)
        self._refresh_bbox(instance)
        return True

    def _cap_native_state(self, instance, staged):
        if staged.size <= self.max_points_per_object:
            return staged
        _, odds, member, support, _ = staged.arrays()
        keep = self._cap_record_indices(instance.instance_id, np.arange(staged.size, dtype=np.int64),
                                       odds, member, support if self.tracks_support else None,
                                       staged.existing_count)
        return staged.subset(keep, self.tracks_support)

    def _fuse_points(self, instance: ObjectInstance, new_points_world: np.ndarray) -> None:
        """Union new points into the instance, keeping per-point arrays aligned.

        New points enter with neutral (zero) log-odds and membership; voxel
        deduplication prefers the existing point (with its accumulated
        evidence) whenever an old and a new point share a voxel, because the
        existing points come first in the concatenation and np.unique keeps
        the first occurrence.
        """
        if new_points_world.shape[0] == 0:
            return
        if self._native_fuse_points(instance,new_points_world):
            return
        n_new = new_points_world.shape[0]
        if self.tracks_support:
            instance.point_support = np.concatenate([self._support(instance), np.ones(n_new)])
        instance.point_capture = np.concatenate([self._captures(instance),
                                                 np.full(n_new, self.capture_id, np.int64)])
        instance.points_world = np.concatenate([instance.points_world, new_points_world], axis=0)
        instance.point_log_odds = np.concatenate([instance.point_log_odds, np.zeros(n_new)])
        instance.point_membership = np.concatenate([instance.point_membership, np.zeros(n_new)])
        keep = self._cap_indices(instance, voxel_downsample_indices(instance.points_world, self.voxel_size),
                                 n_existing=instance.points_world.shape[0] - n_new)
        self._subset_points(instance, keep)

    def _cap_indices(self, instance: ObjectInstance, keep: np.ndarray, n_existing: int | None = None) -> np.ndarray:
        """Bound ``keep`` (indices into the instance's per-point arrays) to the point budget.

        A uniform resample threw away points that carry accumulated evidence
        and replaced them with neutral new ones, so large objects flickered
        and re-learned their occupancy every frame. Priority instead goes to
        points with evidence (non-zero log-odds or membership), then to the
        rest of the existing points (indices below ``n_existing``; all when
        None), and only the remaining budget is filled from new points.
        Within the tier that overflows, a seeded uniform sample keeps the
        spatial coverage even.
        """
        cap = self.max_points_per_object
        if keep.size <= cap:
            return keep
        n_existing = instance.points_world.shape[0] if n_existing is None else n_existing
        return self._cap_record_indices(instance.instance_id,keep,instance.point_log_odds,instance.point_membership,
                                        self._support(instance) if self.tracks_support else None,n_existing)

    def _cap_record_indices(self, instance_id, keep, log_odds, membership, support, n_existing):
        cap = self.max_points_per_object
        evidence = (log_odds[keep] != 0) | (membership[keep] != 0)
        if support is not None:
            evidence |= support[keep] > 1
        existing = keep < n_existing
        rng = np.random.default_rng(instance_id)
        chosen: list[np.ndarray] = []
        budget = cap
        for tier in (keep[existing & evidence], keep[existing & ~evidence], keep[~existing]):
            if budget <= 0:
                break
            if tier.size > budget:
                tier = rng.choice(tier, size=budget, replace=False)
            chosen.append(tier)
            budget -= tier.size
        return np.sort(np.concatenate(chosen))

    @staticmethod
    def boxes_in_view(bboxes: np.ndarray, K: np.ndarray, T_world_from_cam: np.ndarray, image_shape) -> np.ndarray:
        return ObjectMap.box_views(bboxes, K, T_world_from_cam, image_shape)[0]

    @staticmethod
    def box_views(bboxes: np.ndarray, K: np.ndarray, T_world_from_cam: np.ndarray, image_shape):
        """Batched frustum test: False only for boxes provably outside the image.

        Every point of a box lies inside the convex hull of its corners, so
        with all corners in front of the camera the projected envelope bounds
        every point's projection. A box with corners on both sides of the
        camera plane is kept (its projection is not meaningful; the per-point
        test decides). One vectorized projection covers the whole map, which
        is what keeps the per-frame cost flat when most instances are behind
        the robot. Return the visibility flags and projected envelopes with
        minimum and maximum depth so a track can reuse the same projection.
        """
        boxes = np.asarray(bboxes, dtype=np.float64).reshape(-1, 6)
        n = boxes.shape[0]
        if n == 0:
            return np.zeros(0, dtype=bool), np.empty((0, 6))
        height, width = image_shape[0], image_shape[1]
        camera_from_world = invert_se3(T_world_from_cam)
        mode = native.dot_mode()
        if (mode is not None and hasattr(native.object_kernels, "project_box_views")
                and np.isfinite(boxes).all()):
            return native.object_kernels.project_box_views(boxes, K, camera_from_world, width, height, mode)
        lo, hi = boxes[:, :3], boxes[:, 3:]
        corner_mask = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=bool)
        corners = np.where(corner_mask, hi[:, None, :], lo[:, None, :])
        pixels, depths = project_points(K, camera_from_world, corners.reshape(-1, 3))
        pixels, depths = pixels.reshape(n, 8, 2), depths.reshape(n, 8)
        envelopes = np.column_stack((pixels.min(axis=1), pixels.max(axis=1),
                                     depths.min(axis=1), depths.max(axis=1)))
        x1, y1, x2, y2, near, far = envelopes.T
        overlaps = (x2 + 1 > 0) & (y2 + 1 > 0) & (x1 - 1 < width) & (y1 - 1 < height)
        return (far > 0) & ((near <= 0) | overlaps), envelopes

    @classmethod
    def may_be_in_view(cls, bbox3d: np.ndarray, K: np.ndarray, T_world_from_cam: np.ndarray, image_shape) -> bool:
        return bool(cls.boxes_in_view(np.asarray(bbox3d)[None, :], K, T_world_from_cam, image_shape)[0])

    def _apply_evidence(
        self,
        instance: ObjectInstance,
        K: np.ndarray,
        T_world_from_cam: np.ndarray,
        depth_image: np.ndarray | None,
        detection: Detection2D | None = None,
        in_view: bool | None = None,
    ) -> tuple[int, int, int]:
        """Run Eq. (7)-(9) over the instance's points and, when a detection is
        associated this frame, the per-point membership update; then prune
        points that either evidence has ruled out. Returns how many points
        the depth confirmed (observable), how many it saw through
        (disappeared), and how many project into the image where it has no
        reading this frame.

        Instances whose box is entirely outside the view get no evidence from
        this frame (every point would be OUT_OF_VIEW), so their per-point
        work is skipped outright: in a long deployment most of the map is
        behind the robot at any moment, and this keeps the update cost
        proportional to what the camera sees rather than to the map.
        ``in_view`` passes a visibility verdict computed in batch by the
        caller; ``None`` runs the per-instance test here.
        """
        if self.frame_geometry_conflict or instance.points_world.shape[0] == 0 or depth_image is None or not self.geometric_consistency:
            return 0, 0, 0
        if in_view is False:
            return 0, 0, 0
        if in_view is None and self.cull_out_of_view \
                and not self.may_be_in_view(instance.bbox3d, K, T_world_from_cam, depth_image.shape):
            return 0, 0, 0
        state = object_records.current(instance)
        if state is not None and (self.tracks_support or not len(instance.point_support)):
            classification = self._prepared_classification(instance, K, T_world_from_cam, depth_image)
            if classification is None:
                states, _, pixels = gc.project_and_classify(K, T_world_from_cam, depth_image,
                                                           instance.points_world, self.tau_eps,
                                                           self.contradiction_window_px)
            else:
                states, pixels = classification
            inside = (_inside_detection(pixels, detection, self.membership_margin_px)
                      if detection is not None and self.semantic_fusion and self.allow_mask_geometry else None)
            preserve = self._preserve_compact_body(instance)
            next_state, confirmed, seen_through, unread, contradicted, removed = state.evidence(
                states, pixels, inside, *_OCCUPANCY_STEPS, gc.LOG_ODDS_MIN, gc.LOG_ODDS_MAX,
                *_MEMBERSHIP_STEPS, 8., self.effective_prune_log_odds, self.prune_membership,
                preserve, self.tracks_support)
            object_records.commit(instance, object_records.stage(instance, next_state))
            if not preserve:
                instance.points_contradicted += contradicted
            if removed:
                self._refresh_bbox(instance)
            return confirmed, seen_through, unread
        log_odds, states, pixels = gc.update_object_points(
            K, T_world_from_cam, depth_image, instance.points_world, instance.point_log_odds, self.tau_eps,
            contradiction_window_px=self.contradiction_window_px,
            classification=self._prepared_classification(instance, K, T_world_from_cam, depth_image),
        )
        observable = states == gc.GeometricState.OBSERVABLE
        evidence = (int(np.count_nonzero(observable)), int(np.count_nonzero(states == gc.GeometricState.DISAPPEARED)),
                    int(np.count_nonzero((states == gc.GeometricState.OUT_OF_VIEW) & (pixels[:, 0] >= 0))))
        instance.point_log_odds = log_odds
        if detection is not None and self.semantic_fusion and self.allow_mask_geometry:
            inside = _inside_detection(pixels, detection, self.membership_margin_px)
            instance.point_membership = sf.update_point_membership(instance.point_membership, observable, inside)

        contradicted = gc.prune_mask(instance.point_log_odds, self.effective_prune_log_odds)
        if self._preserve_compact_body(instance):
            # Keep the last supported body intact while accumulating evidence.
            # Unknown/occluded points retain their prior; contradicted points
            # can retire the whole body instead of leaving a floor fragment.
            return evidence
        instance.points_contradicted += int(contradicted.sum())
        keep = ~(contradicted | (instance.point_membership < self.prune_membership))
        if not np.all(keep):
            self._subset_points(instance, keep)
        return evidence

    def prepare_evidence(self, instances, K: np.ndarray, T_world_from_cam: np.ndarray,
                         depth_image: np.ndarray | None) -> None:
        """Project and classify the points of every instance about to receive evidence, in one pass.

        :meth:`_apply_evidence` then uses an instance's prepared
        classification instead of projecting its points itself, but only
        while the instance still holds the very point array that was
        projected and is updated with the same ``K``, pose and depth image
        objects; anything else is classified on the spot. Clear with
        :meth:`discard_prepared_evidence`.
        """
        self._prepared_evidence = None
        self.frame_geometry_conflict = False
        if depth_image is None or not self.geometric_consistency:
            return
        chosen = [instance for instance in instances if instance.points_world.shape[0] > 0]
        if not chosen:
            return
        results = gc.project_and_classify_many(
            K, T_world_from_cam, depth_image, [instance.points_world for instance in chosen], self.tau_eps,
            self.contradiction_window_px)
        if hasattr(native.object_record_kernels, "count_evidence"):
            counts = native.object_record_kernels.count_evidence([row[0] for row in results])
        else:
            counts = [(int(np.count_nonzero(states == gc.GeometricState.OBSERVABLE)),
                       int(np.count_nonzero(states == gc.GeometricState.DISAPPEARED)))
                      for states, _, _ in results]
        by_id = {instance.instance_id: count for instance, count in zip(chosen, counts)}
        totals = sum(c for c, _ in by_id.values()), sum(d for _, d in by_id.values())
        self._prepared_evidence = (K, T_world_from_cam, depth_image, {
            instance.instance_id: (instance.points_world, states, pixels)
            for instance, (states, _delta_d, pixels) in zip(chosen, results)
        }, by_id, totals)

        if self.guard_scene_inconsistency:
            checked = []
            for obj in chosen:
                if obj.status not in (ObjectStatus.ACTIVE, ObjectStatus.OCCLUDED) or self.is_dynamic(obj):
                    continue
                c, d = by_id[obj.instance_id]
                if c + d >= _MIN_CHECKED_POINTS:
                    checked.append((c, d))
            if (len(checked) >= 2 and sum(c + d for c, d in checked) >= _MIN_VIEW_POINTS
                    and all(c / (c + d) <= self.disappeared_occupied_fraction for c, d in checked)):
                self.frame_geometry_conflict = True
                self.stats["scene_geometry_conflicts"] += 1

    def discard_prepared_evidence(self) -> None:
        self._prepared_evidence = None
        self.frame_geometry_conflict = False

    def _prepared_classification(self, instance: ObjectInstance, K: np.ndarray, T_world_from_cam: np.ndarray,
                                 depth_image: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        prepared = self._prepared_evidence
        if prepared is None or prepared[0] is not K or prepared[1] is not T_world_from_cam \
                or prepared[2] is not depth_image:
            return None
        entry = prepared[3].get(instance.instance_id)
        if entry is None or entry[0] is not instance.points_world:
            return None
        return entry[1], entry[2]

    def visible_bbox(self, instance: ObjectInstance, K: np.ndarray, T_world_from_cam: np.ndarray,
                     depth_image: np.ndarray | None, min_points: int = 3) -> np.ndarray | None:
        """Image box ``[x1, y1, x2, y2]`` of the instance's points the depth image does not rule out.

        Where the object can be seen in this frame, as opposed to where its
        track predicts it or its whole 3D box projects: occlusion and the
        image border leave only part of an object visible, and its detection
        boxes only that part. A point counts when it projects into the image
        and the depth there neither lies in front of it (hidden) nor behind it
        (seen through): confirmed points, and points on pixels without a
        reading, so an object whose own depth is missing still has the part
        nothing nearer covers. Uses the classification
        :meth:`prepare_evidence` computed for this frame when there is one.
        None without depth or with fewer than ``min_points`` such points.
        """
        if depth_image is None or instance.points_world.shape[0] == 0:
            return None
        prepared = self._prepared_classification(instance, K, T_world_from_cam, depth_image)
        if prepared is None:
            states, _delta_d, pixels = gc.project_and_classify(
                K, T_world_from_cam, depth_image, instance.points_world, self.tau_eps, self.contradiction_window_px)
        else:
            states, pixels = prepared
        unread = (states == gc.GeometricState.OUT_OF_VIEW) & (pixels[:, 0] >= 0)  # in the image, no reading
        seen = pixels[(states == gc.GeometricState.OBSERVABLE) | unread]
        if len(seen) < min_points:
            return None
        return np.array([seen[:, 0].min(), seen[:, 1].min(), seen[:, 0].max() + 1, seen[:, 1].max() + 1],
                        dtype=np.float64)

    def _preserve_compact_body(self, instance: ObjectInstance) -> bool:
        return self.is_dynamic(instance) and self.dynamic_geometry_min_extent_fraction > 0

    def _body_contradicted(self, instance: ObjectInstance) -> bool:
        if not self._preserve_compact_body(instance) or not len(instance.points_world):
            return False
        supported = ((instance.point_log_odds >= self.effective_prune_log_odds)
                     & (instance.point_membership >= self.prune_membership))
        if supported.all():
            return False
        if not supported.any():
            return True
        reference = np.ptp(instance.points_world, axis=0)
        remaining = np.ptp(instance.points_world[supported], axis=0)
        # Ignore thin/unobserved axes: a single viewed surface is not a full
        # volume. Compare only axes spanning at least four voxel cells.
        measured = reference >= 4 * self.voxel_size
        return bool(np.any(remaining[measured] < reference[measured] * self.dynamic_geometry_min_extent_fraction))

    # -------------------------------------------------------------- lifecycle
    def spawn(
        self,
        bbox_2d: np.ndarray,
        points_world: np.ndarray,
        label: str,
        score: float,
        stamp: float,
        embedding: np.ndarray | None = None,
    ) -> ObjectInstance:
        """Create a new tentative instance from an unmatched detection."""
        instance_id = self._next_id
        self._next_id += 1

        fused_points = voxel_downsample(self.validated_measurement(points_world), self.voxel_size)
        if len(fused_points) > self.max_points_per_object:
            # All points on a new object are in the same priority tier. Use
            # the same deterministic sampling policy as later fusion.
            rng = np.random.default_rng(instance_id)
            keep = rng.choice(len(fused_points), size=self.max_points_per_object, replace=False)
            fused_points = fused_points[np.sort(keep)]
        n = fused_points.shape[0]
        staged = object_records.spawned(fused_points, self.capture_id, self.tracks_support)
        if staged is not None:
            points, odds, membership, support, captures = staged[1]
        else:
            points, odds, membership = fused_points, np.zeros(n), np.zeros(n)
            support = np.ones(n) if self.tracks_support else np.zeros(0)
            captures = np.full(n, self.capture_id, np.int64)
        instance = ObjectInstance(
            instance_id=instance_id,
            label_belief=sf.new_belief(label, score),
            points_world=points,
            point_capture=captures,
            box_capture=self.capture_id if n else -1,
            point_log_odds=odds,
            point_membership=membership,
            point_support=support,
            bbox3d=np.zeros(6),
            status=ObjectStatus.TENTATIVE,
            track=init_track(bbox_2d),
            first_seen_stamp=stamp,
            latest_stamp=stamp,
            frames_since_seen=0,
            hits=1,
            geometry_stamp=stamp if n else None,
            geometry_hits=1 if n else 0,
            geometry_match_stamps=[float(stamp)] if n else [],
            match_stamps=[float(stamp)],
        )
        if staged is not None:
            object_records.commit(instance, staged)
        if embedding is not None:
            instance.embedding, instance.embedding_count = update_running_embedding(None, 0, embedding)
        if n:
            instance.bbox3d = self._instance_bbox(instance)
            self._update_measured_motion(instance, fused_points, label, stamp)
        self._raise_existence(instance, score)
        self.objects[instance_id] = instance
        return instance

    def update_matched(
        self,
        instance: ObjectInstance,
        track: TrackKalmanState,
        new_points_world: np.ndarray,
        detection: Detection2D,
        stamp: float,
        K: np.ndarray,
        T_world_from_cam: np.ndarray,
        depth_image: np.ndarray,
        in_view: bool | None = None,
    ) -> None:
        """Fuse a newly-associated detection into an existing instance.

        Runs the geometric-consistency update (Eq. 7-9) and the per-point
        membership update over the instance's existing points, merges in the
        freshly back-projected points from this frame's detection, and fuses
        the semantic label (Eq. 10) exactly once. When geometry confirmed the
        existing points observable -- the detection landed on the object we
        already had rather than on something new in front of it -- that
        update uses the sharper corroborated likelihood
        (``sf.P_SELF_CORROBORATED``). ``in_view`` passes the caller's batched
        frustum verdict through to the evidence update.
        """
        prior_status = instance.status
        instance.track = track
        if not detection.observed:
            # A short optical-flow continuation can maintain the image track.
            # Only the actual range image can contribute fresh evidence.
            self.update_unmatched(instance, K, T_world_from_cam, depth_image, in_view=in_view,
                                  detections_evaluated=False)
            return
        instance.latest_stamp = stamp
        instance.frames_since_seen = 0
        instance.missed_detection_frames = 0
        instance.hits += 1
        instance.match_stamps = _recent_matches(instance.match_stamps + [float(stamp)])
        new_points_world = (self.validated_measurement(new_points_world)
                            if self.allow_mask_geometry and not self.frame_geometry_conflict
                            else np.zeros((0, 3)))
        has_geometry = bool(len(new_points_world))
        if has_geometry:
            self._update_measured_motion(instance, new_points_world, detection.label, stamp)
        dynamic = self.is_dynamic(instance, detection.label)

        # A detection lacking a measured body can maintain its image identity,
        # but may not silently acquire geometric confidence or erase occupied
        # points by an uncertain segmentation mask. Real range evidence still
        # checks static geometry (unless the whole frame is inconsistent).
        confirmed = seen_through = 0
        if has_geometry or not dynamic:
            confirmed, seen_through, _ = self._apply_evidence(
                instance, K, T_world_from_cam, depth_image,
                detection if has_geometry else None, in_view=in_view)
        corroborated = confirmed > 0
        if has_geometry or corroborated or instance.geometry_stamp is None:
            self._raise_existence(instance, detection.score)
        if has_geometry or corroborated:
            instance.seen_through_frames = 0
            instance.points_contradicted = 0

        if has_geometry:
            if not dynamic and not self.has_measured_geometry(instance) and instance.geometry_stamp is not None:
                # Previous body was lost. A new measured body must earn fresh
                # independent 3D observations before becoming active again.
                instance.geometry_hits = 0
                instance.geometry_match_stamps = []
            if dynamic:
                # Latest supported body, not its swept historical volume.
                instance.obb_state = persistent_obb.historical(instance.obb_state,"body_replaced")
                object_records.cleared(instance)
            else:
                self._reinforce_support(instance, new_points_world, K, T_world_from_cam, depth_image)
            self._fuse_points(instance, new_points_world)
            if float(stamp) not in instance.geometry_match_stamps:
                instance.geometry_hits += 1
                instance.geometry_match_stamps = _recent_matches(instance.geometry_match_stamps + [float(stamp)])
            instance.geometry_stamp = stamp
        if not self.has_measured_geometry(instance):
            if instance.geometry_stamp is not None:
                self._lose_geometry(instance)
            else:
                instance.status = ObjectStatus.TENTATIVE
        elif prior_status in (ObjectStatus.ACTIVE, ObjectStatus.OCCLUDED) and self.has_trusted_geometry(instance):
            instance.status = ObjectStatus.ACTIVE if has_geometry or corroborated else ObjectStatus.OCCLUDED
        else:
            instance.status = (ObjectStatus.UNLOCALIZED if prior_status == ObjectStatus.UNLOCALIZED
                               else ObjectStatus.TENTATIVE)

        if self.semantic_fusion:
            instance.label_belief = sf.fuse_label(
                instance.label_belief, detection.label, detection.score,
                p_self=sf.P_SELF_CORROBORATED if corroborated else sf.P_SELF)
        else:
            instance.label_belief = sf.new_belief(detection.label, detection.score)  # the latest detection decides
        if detection.embedding is not None:
            instance.embedding, instance.embedding_count = update_running_embedding(
                instance.embedding, instance.embedding_count, detection.embedding)

    def revive(
        self,
        instance: ObjectInstance,
        new_points_world: np.ndarray,
        detection: Detection2D,
        stamp: float,
        K: np.ndarray,
        T_world_from_cam: np.ndarray,
        depth_image: np.ndarray,
        relocated: bool,
    ) -> None:
        """Bring a retired (disappeared) instance back under its own ID.

        Back in the same place, its old points are kept and re-judged by the
        evidence update like any re-observed object. Relocated, the old
        geometry describes where it *was*, so the point set restarts from
        this detection while the ID, label belief, appearance, and trajectory
        (which now records the move) carry over.
        """
        if relocated or instance.points_world.shape[0] == 0 or instance.status == ObjectStatus.UNLOCALIZED:
            if self.min_geometry_hits > 1:
                instance.geometry_hits = 0
                instance.geometry_match_stamps = []
            instance.motion_tracks.clear()
            instance.obb_state = persistent_obb.historical(instance.obb_state,"body_replaced")
            object_records.cleared(instance)
        self.update_matched(
            instance, init_track(detection.bbox), new_points_world, detection, stamp, K, T_world_from_cam, depth_image,
        )

    def reactivate(
        self,
        instance: ObjectInstance,
        new_points_world: np.ndarray,
        detection: Detection2D,
        stamp: float,
        K: np.ndarray,
        T_world_from_cam: np.ndarray,
        depth_image: np.ndarray,
        in_view: bool | None = None,
    ) -> None:
        """Re-attach a detection that matched in 3D but not in 2D (Sec. IV-B re-activation).

        The 2D tracklet state is re-seeded from the detection -- its prediction
        was what failed -- while the 3D state, label belief, and instance ID
        all carry over untouched.
        """
        self.update_matched(
            instance, init_track(detection.bbox), new_points_world, detection, stamp, K, T_world_from_cam, depth_image,
            in_view=in_view,
        )

    def update_unmatched(
        self,
        instance: ObjectInstance,
        K: np.ndarray,
        T_world_from_cam: np.ndarray,
        depth_image: np.ndarray | None,
        in_view: bool | None = None,
        detections_evaluated: bool = True,
    ) -> None:
        """Advance an instance with no detection this frame: re-evaluate geometric
        evidence only (Sec. IV-B.3), which is how disappearances are detected
        even though no 2D detection ever fires "removed".

        A detector miss is only charged when the detector could have seen the
        instance: the frame's detections were evaluated, the instance is in
        view, and -- for an instance with mapped points and a depth image --
        at least one point was confirmed observable. An object that was seen
        once and then left the view (or hid behind something) is not a
        false positive. Without depth, visibility falls back to ``in_view``
        (the frustum test; 2D-only tracks count as visible) so tentative
        tracks still expire on detector misses alone. ``depth_image=None``
        applies no geometric evidence and leaves the status untouched apart
        from that expiry.
        """
        if self.frame_geometry_conflict:
            return
        instance.frames_since_seen += 1
        was_trusted = self.has_trusted_geometry(instance)
        confirmed, seen_through, unread = self._apply_evidence(instance, K, T_world_from_cam, depth_image,
                                                               in_view=in_view)
        self._count_seen_through(instance, confirmed, seen_through, unread, K, T_world_from_cam, depth_image)
        if depth_image is None or instance.points_world.shape[0] == 0 or not self.geometric_consistency:
            visible = in_view is not False
        else:
            visible = confirmed > 0
        if detections_evaluated and visible:
            instance.missed_detection_frames += 1
            protected = (self.existence_require_geometry_absence
                         and (was_trusted or instance.status == ObjectStatus.UNLOCALIZED))
            if protected:
                self.stats["protected_detector_misses"] += 1
            if self.tracks_existence and not protected:
                instance.existence_log_odds -= self.existence_miss_penalty
                if instance.existence_log_odds < self.existence_cull_log_odds:
                    # Repeatedly visible to the detector and not re-detected:
                    # culled even when confirmed, whatever its geometry says.
                    self.stats["existence_culled"] += 1
                    instance.status = ObjectStatus.DISAPPEARED
                    return

        if instance.status == ObjectStatus.TENTATIVE and instance.missed_detection_frames > self.tentative_max_age:
            # Never corroborated: a one-off false detection, not an object.
            instance.status = ObjectStatus.DISAPPEARED
            return
        if depth_image is None:
            return
        if instance.status == ObjectStatus.UNLOCALIZED and not self.has_trusted_geometry(instance):
            return  # an image identity with last-known history is not proof of current removal
        if confirmed + seen_through == 0:
            # Unknown or hidden rays are not new negative evidence.
            if instance.status == ObjectStatus.ACTIVE and instance.frames_since_seen > self.max_occlusion_frames:
                instance.status = ObjectStatus.OCCLUDED
            return

        # Score survivors against everything that has been ruled out since the
        # last detection, so pruning contradicted points can't launder an
        # object back to "intact" (see ObjectInstance.points_contradicted).
        alive = instance.points_world.shape[0]
        if alive == 0 and instance.status == ObjectStatus.TENTATIVE and instance.geometry_stamp is None:
            return  # retain the 2D-only track until its detector-miss budget expires
        seen_through_long_enough = (self.disappeared_seen_through_frames > 0
                                    and instance.seen_through_frames >= self.disappeared_seen_through_frames)
        compact = self._preserve_compact_body(instance)
        lost_geometry = not self.has_measured_geometry(instance) and instance.geometry_stamp is not None
        can_occlude = instance.status not in (ObjectStatus.TENTATIVE, ObjectStatus.UNLOCALIZED)
        stale = confirmed < _MIN_CHECKED_POINTS and instance.frames_since_seen > self.max_occlusion_frames
        if hasattr(native.object_record_kernels, "assess_body"):
            action = native.object_record_kernels.assess_body(
                instance.points_world, instance.point_log_odds, instance.point_membership,
                instance.points_contradicted, self.disappeared_occupied_fraction, self.active_occupied_fraction,
                self.dynamic_geometry_min_extent_fraction if compact else 0., 4 * self.voxel_size,
                self.effective_prune_log_odds, self.prune_membership, seen_through_long_enough,
                lost_geometry, can_occlude, stale)
            if action == ObjectStatus.UNLOCALIZED:
                self._lose_geometry(instance)
            elif action:
                instance.status = ObjectStatus(action)
            return

        # Keep integer counts until the final division. Reconstructing a
        # count from mean * alive can flip an inclusive threshold by one ulp.
        occupied = int(np.count_nonzero(instance.point_log_odds >= 0.0))
        denominator = alive if compact else alive + instance.points_contradicted
        fraction = occupied / denominator if denominator else 0.0
        if alive == 0 or fraction <= self.disappeared_occupied_fraction or self._body_contradicted(instance) \
                or seen_through_long_enough:
            instance.status = ObjectStatus.DISAPPEARED
        elif lost_geometry:
            self._lose_geometry(instance)
        elif can_occlude and (fraction < self.active_occupied_fraction or stale):
            instance.status = ObjectStatus.OCCLUDED

    def _count_seen_through(self, instance: ObjectInstance, confirmed: int, seen_through: int, unread: int,
                            K: np.ndarray, T_world_from_cam: np.ndarray, depth_image: np.ndarray | None) -> None:
        """Advance ``instance.seen_through_frames`` by this frame's verdict on the part of it the camera checked.

        The occupied fraction judges an object by all its points, and points
        hidden since it was last detected keep their old confirmations: a
        removed object whose spot the camera sees only partly, past
        something in front of it, never drops below
        ``disappeared_occupied_fraction`` however clearly the visible part
        is empty. A rigid object is there or not, so the part the depth
        checked this frame speaks for the whole: with at least
        ``_MIN_CHECKED_POINTS`` checked, a frame that confirms at most
        ``disappeared_occupied_fraction`` of them counts as seen through, one
        that confirms at least ``active_occupied_fraction`` resets the
        count, and anything else or a hidden view leaves it.

        A seen-through frame is weighed by how the rest of the view agrees
        with the map (:meth:`_view_agreement`). A pose or depth glitch
        contradicts everything in view, a removal only the removed object:
        when the other instances in view are seen through as well, the frame
        does not count; when they are confirmed, the frame is conclusive and
        retires the instance at once, provided the depth also read most of
        the instance where it is in view (``unread`` of its points project
        into the image where there is no reading) and checked at least
        ``_MIN_CONCLUSIVE_SHARE`` of it. A dark or absorptive object returns
        no depth, and only its outline, which rounds onto the background, is
        then checked and seen through; a sliver at the image border is no
        view of the object either. Otherwise, or with too little else in
        view to tell, the frame counts once towards
        ``disappeared_seen_through_frames``.
        """
        checked = confirmed + seen_through
        if checked < _MIN_CHECKED_POINTS:
            return
        share = confirmed / checked
        if share <= self.disappeared_occupied_fraction:
            agreement = self._view_agreement(instance, K, T_world_from_cam, depth_image)
            if agreement is not None and agreement <= self.disappeared_occupied_fraction:
                return  # the whole view disagrees with the map: a bad frame, not a removal
            instance.seen_through_frames += 1
            conclusive = (agreement is not None and agreement >= self.active_occupied_fraction
                          and checked / (checked + unread) >= self.active_occupied_fraction
                          and checked / max(1, len(instance.points_world)) >= _MIN_CONCLUSIVE_SHARE)
            if conclusive:
                instance.seen_through_frames = max(instance.seen_through_frames, self.disappeared_seen_through_frames)
        elif share >= self.active_occupied_fraction:
            instance.seen_through_frames = 0

    def _view_agreement(self, instance: ObjectInstance, K: np.ndarray, T_world_from_cam: np.ndarray,
                        depth_image: np.ndarray | None) -> float | None:
        """Share of the checked points of the other instances in view that this frame confirms.

        From the classification :meth:`prepare_evidence` computed for this
        frame (the same ``K``, pose and depth image objects); None without
        one, or with fewer than ``_MIN_VIEW_POINTS`` points checked
        elsewhere in view.
        """
        prepared = self._prepared_evidence
        if prepared is None or prepared[0] is not K or prepared[1] is not T_world_from_cam \
                or prepared[2] is not depth_image:
            return None
        # Each verdict excludes its own instance from the same frame totals.
        own_hit, own_miss = prepared[4].get(instance.instance_id, (0, 0))
        confirmed, seen_through = prepared[5][0] - own_hit, prepared[5][1] - own_miss
        if confirmed + seen_through < _MIN_VIEW_POINTS:
            return None
        return confirmed / (confirmed + seen_through)

    def confirm_tentative(self, instance: ObjectInstance, min_hits: int) -> None:
        """Promote a tentative track to active once it has enough corroborating hits."""
        if instance.status in (ObjectStatus.ACTIVE, ObjectStatus.OCCLUDED) and not self.has_trusted_geometry(instance):
            self._lose_geometry(instance)
        if instance.status not in (ObjectStatus.TENTATIVE, ObjectStatus.UNLOCALIZED):
            return
        if instance.status == ObjectStatus.TENTATIVE and sf.should_discard_instance(
            instance.label_belief, self.min_label_confidence,
            self.min_observations_for_confidence_check, instance.hits,
        ):
            instance.status = ObjectStatus.DISAPPEARED
            return
        if instance.hits >= min_hits and self.has_trusted_geometry(instance):
            instance.status = (ObjectStatus.ACTIVE if instance.geometry_stamp == instance.latest_stamp
                               else ObjectStatus.OCCLUDED)

    # ---------------------------------------------------------------- merging
    def _merge_into(self, keep: ObjectInstance, drop: ObjectInstance) -> None:
        # Duplicate detections from one frame are one observation, including
        # when their combined geometry is tested for confirmation below.
        shared_hits = len(set(keep.match_stamps) & set(drop.match_stamps))
        total_hits = max(keep.hits, drop.hits, keep.hits + drop.hits - shared_hits)
        shared_geometry = len(set(keep.geometry_match_stamps) & set(drop.geometry_match_stamps))
        geometry_hits = max(keep.geometry_hits, drop.geometry_hits,
                            keep.geometry_hits + drop.geometry_hits - shared_geometry)
        geometry_stamps = _recent_matches(keep.geometry_match_stamps + drop.geometry_match_stamps)
        prior_obb = keep.obb_state
        merged_obb = keep.obb_state or drop.obb_state
        if self.is_dynamic(keep) or self.is_dynamic(drop):
            # Preserve the oldest ID without reviving an older body position.
            newest = max((keep, drop), key=lambda o: (o.geometry_stamp if o.geometry_stamp is not None else -np.inf,
                                                     len(o.points_world)))
            merged_obb = newest.obb_state
            object_records.copy_geometry(keep, newest, copy=True)
            keep.bbox3d = newest.bbox3d.copy()
            keep.geometry_stamp = newest.geometry_stamp
            keep.box_capture = newest.box_capture
            keep.box_corners = None if newest.box_corners is None else newest.box_corners.copy()
        else:
            left, right = object_records.current(keep), object_records.current(drop)
            staged = None
            if (left is not None and right is not None
                    and (self.tracks_support or not (len(keep.point_support) or len(drop.point_support)))):
                try:
                    staged = left.merge(right, self.voxel_size, self.tracks_support)
                except ValueError:
                    pass
            if staged is not None:
                staged = self._cap_native_state(keep, staged)
                object_records.commit(keep, object_records.stage(keep, staged))
                previous_hits, keep.hits = keep.hits, total_hits
                self._refresh_bbox(keep)
                keep.hits = previous_hits
            else:
                # Keep both instances' per-point evidence, then dedupe; `keep`
                # comes first so its points win shared voxels.
                support = None
                if self.tracks_support:
                    support = np.concatenate([self._support(keep), self._support(drop)])
                keep.point_capture = np.concatenate([self._captures(keep), self._captures(drop)])
                keep.points_world = np.concatenate([keep.points_world, drop.points_world], axis=0)
                keep.point_log_odds = np.concatenate([keep.point_log_odds, drop.point_log_odds])
                keep.point_membership = np.concatenate([keep.point_membership, drop.point_membership])
                if support is not None and len(support):
                    # A shared voxel keeps the better-supported record of the two.
                    _, cells = np.unique(np.floor(keep.points_world / self.voxel_size).astype(np.int64), axis=0,
                                         return_inverse=True)
                    cells = cells.ravel()
                    best = np.zeros(cells.max() + 1)
                    np.maximum.at(best, cells, support)
                    keep.point_support = best[cells]
                idx = self._cap_indices(keep, voxel_downsample_indices(keep.points_world, self.voxel_size))
                previous_hits, keep.hits = keep.hits, total_hits
                self._subset_points(keep, idx)
                keep.hits = previous_hits
            stamps = [o.geometry_stamp for o in (keep, drop) if o.geometry_stamp is not None]
            keep.geometry_stamp = max(stamps, default=None)

        merged_belief: dict[str, float] = {}
        for belief, weight in ((keep.label_belief, keep.hits), (drop.label_belief, drop.hits)):
            for label, prob in belief.items():
                merged_belief[label] = merged_belief.get(label, 0.0) + weight * prob
        norm = sum(merged_belief.values()) or 1.0
        keep.label_belief = sf.prune_low_confidence_labels({k: v / norm for k, v in merged_belief.items()})

        if drop.embedding is not None:
            if keep.embedding is None:
                keep.embedding, keep.embedding_count = drop.embedding, drop.embedding_count
            else:
                total = keep.embedding_count + drop.embedding_count
                mixed = keep.embedding * keep.embedding_count + drop.embedding * drop.embedding_count
                keep.embedding = (mixed / max(float(np.linalg.norm(mixed)), 1e-8)).astype(np.float32)
                keep.embedding_count = total

        keep.hits = total_hits
        keep.geometry_hits = geometry_hits
        keep.geometry_match_stamps = geometry_stamps
        keep.is_moving = keep.is_moving or drop.is_moving
        keep.motion_tracks.clear()
        keep.match_stamps = _recent_matches(keep.match_stamps + drop.match_stamps)
        keep.seen_through_frames = min(keep.seen_through_frames, drop.seen_through_frames)
        keep.existence_log_odds = max(keep.existence_log_odds, drop.existence_log_odds)
        keep.missed_detection_frames = min(keep.missed_detection_frames, drop.missed_detection_frames)
        keep.frames_since_seen = min(keep.frames_since_seen, drop.frames_since_seen)
        keep.first_seen_stamp = min(keep.first_seen_stamp, drop.first_seen_stamp)
        if drop.latest_stamp > keep.latest_stamp:
            keep.latest_stamp = drop.latest_stamp
            keep.track = drop.track
        if _STATUS_RANK[drop.status] > _STATUS_RANK[keep.status]:
            keep.status = drop.status
        keep.obb_state = persistent_obb.transferred(prior_obb,merged_obb,"duplicate_merge")
        del self.objects[drop.instance_id]

    def merge_duplicates(self, iou_threshold: float = 0.3, distance_threshold: float = 0.25,
                         alternating_min_overlap: float = 0.0,
                         alternating_min_frames: int = 3) -> list[tuple[int, int]]:
        """Merge live instances that are one physical object.

        Duplicates arise when a detection failed to associate for a frame or
        two and spawned a second instance for the same physical object. Two
        instances merge when either
        - their labels are compatible and their boxes overlap by more than
          ``iou_threshold`` IoU or their centres lie within
          ``distance_threshold`` without having been detected together; or
        - they take turns being detected: at least ``alternating_min_overlap``
          of the smaller box lies inside the other, both were matched since
          the younger appeared, over at least ``alternating_min_frames`` frames
          between them, and never in the same frame. That is one object whose
          detector label flickers (the flipped detections founded and fed the
          second instance), whatever the labels; two objects in one place,
          such as a cushion on a sofa, are detected together. An older
          instance no longer detected since the younger appeared (a handover,
          e.g. a replacement) does not qualify. 0 disables this rule.
        The older instance ID always survives, preserving the identity that
        the scene graph's temporal edges already reference. Returns (kept,
        dropped) ID pairs.
        """
        merged: list[tuple[int, int]] = []
        live = sorted(
            (o for o in self.objects.values()
             if o.status != ObjectStatus.DISAPPEARED and o.points_world.shape[0] > 0),
            key=lambda o: o.instance_id,
        )
        if len(live) < 2:
            return merged
        # Candidate pairs from a KD-tree on centres: two boxes can only overlap
        # when their centres are closer than the sum of their half-diagonals,
        # so a radius of twice the largest half-diagonal (or the distance
        # threshold, if larger) keeps every pair the exhaustive loop would
        # merge, at O(n log n) instead of O(n^2) pair tests. A `keep` that grows
        # by absorbing a duplicate may reach a third instance beyond the
        # radius; that pair is caught on the next frame.
        centers = np.array([o.center for o in live])
        half_diagonals = np.linalg.norm(np.array([o.bbox3d[3:] - o.bbox3d[:3] for o in live]), axis=1) / 2.0
        radius = max(2.0 * float(half_diagonals.max()), distance_threshold) + 1e-6
        neighbours = cKDTree(centers).query_ball_point(centers, r=radius)
        for i, keep in enumerate(live):
            if keep.instance_id not in self.objects:
                continue
            # Exact per-pair bound: two boxes can only overlap (or be within the
            # distance threshold) when their centres are closer than the sum of
            # their half-diagonals plus the threshold; the global radius above
            # is the loosest such bound and admits far too many pairs at scale.
            candidates = np.array(sorted(j for j in neighbours[i] if j > i), dtype=np.int64)
            if candidates.size == 0:
                continue
            distances = np.linalg.norm(centers[candidates] - centers[i], axis=1)
            candidates = candidates[distances <= half_diagonals[i] + half_diagonals[candidates] + distance_threshold]
            for j in candidates:
                drop = live[j]
                if drop.instance_id not in self.objects:
                    continue
                coobserved = bool(set(keep.match_stamps) & set(drop.match_stamps))
                overlap = iou_3d(keep.bbox3d, drop.bbox3d)
                overlap_duplicate = overlap > iou_threshold
                if overlap_duplicate and coobserved and self.merge_coobserved_min_shared > 0:
                    radius = self.voxel_size * .5
                    forward = cKDTree(drop.points_world).query(keep.points_world, distance_upper_bound=radius)[0]
                    reverse = cKDTree(keep.points_world).query(drop.points_world, distance_upper_bound=radius)[0]
                    overlap_duplicate = (min(np.mean(np.isfinite(forward)), np.mean(np.isfinite(reverse)))
                                         >= self.merge_coobserved_min_shared)
                    if not overlap_duplicate:
                        self.stats["coobserved_merge_refusals"] += 1
                duplicate = beliefs_compatible(keep.label_belief, drop.label_belief, self.label_min_mass) and (
                    overlap_duplicate
                    or (float(np.linalg.norm(keep.center - drop.center)) < distance_threshold and not coobserved))
                alternating = not duplicate and alternating_min_overlap > 0 \
                    and _take_turns(keep, drop, alternating_min_frames) \
                    and overlap_3d(keep.bbox3d, drop.bbox3d, self.voxel_size / 2.0) >= alternating_min_overlap
                if not (duplicate or alternating):
                    continue
                if self.size_limits:
                    pad = self.voxel_size / 2.0
                    unpadded = drop.bbox3d + np.array([pad, pad, pad, -pad, -pad, -pad])
                    if self.growth_exceeds_limit(keep, unpadded, (drop.label,)):
                        self.stats["size_refused_merges"] += 1
                        continue
                self._merge_into(keep, drop)
                merged.append((keep.instance_id, drop.instance_id))
                self.stats["alternating_merges"] += int(alternating)
        return merged

    def reconcile_retired(
        self, newly_retired: list[ObjectInstance], min_similarity: float,
    ) -> list[tuple[int, int]]:
        """Fold a relocated object's provisional record under its original ID.

        An object moved before its old spot was confirmed empty is, at the
        time it is detected at the new place, still an *occluded* instance,
        so the detection spawns a provisional instance. Once the old spot is
        confirmed empty and the instance retires, this looks for a live
        instance with a compatible label that first appeared after the
        retired one was last seen and matches its appearance, and merges the
        two: the original ID keeps its history and gains the new geometry,
        and the trajectory records the move. Returns (kept, dropped) ID pairs.

        Appearance alone is weak evidence for "the same object" (two chairs
        of one model look identical), so the candidate must also be
        physically plausible: within ``reconcile_max_distance_m`` of where
        the retired instance was, and first seen within
        ``reconcile_max_gap_sec`` of when it was last seen (0 disables
        either bound).
        """
        merged: list[tuple[int, int]] = []
        for old in newly_retired:
            if old.embedding is None or old.instance_id not in self.objects:
                continue
            best, best_similarity = None, min_similarity
            for candidate in self.objects.values():
                if candidate is old or candidate.status == ObjectStatus.DISAPPEARED or candidate.embedding is None:
                    continue
                if candidate.first_seen_stamp <= old.latest_stamp or candidate.points_world.shape[0] == 0:
                    continue
                if not beliefs_compatible(candidate.label_belief, old.label_belief, self.label_min_mass):
                    continue
                if (self.reconcile_max_gap_sec > 0
                        and candidate.first_seen_stamp - old.latest_stamp > self.reconcile_max_gap_sec):
                    continue
                if (self.reconcile_max_distance_m > 0
                        and float(np.linalg.norm(candidate.center - old.center)) > self.reconcile_max_distance_m):
                    continue
                similarity = cosine_similarity(candidate.embedding, old.embedding)
                if similarity >= best_similarity:
                    best, best_similarity = candidate, similarity
            if best is not None:
                self._absorb_relocated(old, best)
                merged.append((old.instance_id, best.instance_id))
        return merged

    def _absorb_relocated(self, keep: ObjectInstance, moved: ObjectInstance) -> None:
        """``keep`` (retired) takes over ``moved``'s geometry and tracking state."""
        object_records.copy_geometry(keep, moved, copy=False)
        keep.obb_state = persistent_obb.transferred(keep.obb_state,moved.obb_state,"relocated_body")
        keep.box_capture = moved.box_capture
        keep.box_corners = moved.box_corners
        keep.bbox3d = moved.bbox3d
        keep.track = moved.track
        keep.status = moved.status  # the pipeline confirms tentative reconciliations using the combined hits
        keep.latest_stamp = moved.latest_stamp
        keep.frames_since_seen = moved.frames_since_seen
        keep.missed_detection_frames = moved.missed_detection_frames
        keep.points_contradicted = moved.points_contradicted
        keep.geometry_stamp = moved.geometry_stamp
        keep.geometry_hits = moved.geometry_hits
        keep.geometry_match_stamps = moved.geometry_match_stamps.copy()
        keep.is_moving = moved.is_moving
        keep.motion_tracks.clear()
        total_hits = keep.hits + moved.hits
        merged_belief: dict[str, float] = {}
        for belief, weight in ((keep.label_belief, keep.hits), (moved.label_belief, moved.hits)):
            for label, prob in belief.items():
                merged_belief[label] = merged_belief.get(label, 0.0) + weight * prob
        norm = sum(merged_belief.values()) or 1.0
        keep.label_belief = sf.prune_low_confidence_labels({k: v / norm for k, v in merged_belief.items()})
        keep.hits = total_hits
        if moved.embedding is not None and keep.embedding is not None:
            mixed = keep.embedding * keep.embedding_count + moved.embedding * moved.embedding_count
            keep.embedding = (mixed / max(float(np.linalg.norm(mixed)), 1e-8)).astype(np.float32)
            keep.embedding_count += moved.embedding_count
        # History: where it was until it went missing, a gap, then where it turned up.
        left_at = moved.first_seen_stamp
        before = [(s, cap) for s, cap in zip(keep.trajectory, self._trajectory_captures(keep))
                  if s[0] < left_at and s[2] != ObjectStatus.DISAPPEARED.value]
        previous = list(zip(keep.trajectory, self._trajectory_captures(keep)))
        last = before[-1] if before else previous[-1] if previous else (
            (left_at, keep.center, ObjectStatus.DISAPPEARED.value), keep.box_capture)
        history = before + [((left_at, np.array(last[0][1], dtype=np.float64),
                              ObjectStatus.DISAPPEARED.value), last[1])] + [
            (s, cap) for s, cap in zip(moved.trajectory, self._trajectory_captures(moved)) if s[0] >= left_at]
        keep.trajectory = [s for s, _ in history]
        keep.trajectory_capture = [cap for _, cap in history]
        del self.objects[moved.instance_id]

    def compact_disappeared(self, grace_period_frames: int = 60, max_retired: int = 1000) -> list[int]:
        """Retire disappeared instances: keep their identity, release their points.

        A disappeared instance stays in the map -- its ID, label belief, last
        box, appearance, and trajectory are what re-identification and
        "where was it" queries need -- but after ``grace_period_frames`` its
        per-point arrays are released, since the geometry no longer describes
        anything present. Beyond ``max_retired`` retired instances the least
        recently seen are evicted (their IDs are never reused). Returns the
        evicted IDs. Call once per frame: disappeared instances are not
        visited by the per-frame update, so their age advances here.
        """
        retired = [o for o in self.objects.values() if o.status == ObjectStatus.DISAPPEARED]
        for instance in retired:
            instance.frames_since_seen += 1
            if instance.frames_since_seen > grace_period_frames and instance.points_world.shape[0] > 0:
                object_records.cleared(instance)
            if instance.obb_state is not None and instance.obb_state.phase in (
                    persistent_obb.ObbPhase.CURRENT,persistent_obb.ObbPhase.RETAINED,persistent_obb.ObbPhase.PROVISIONAL):
                instance.obb_state = persistent_obb.historical(instance.obb_state,"disappeared")
        evicted: list[int] = []
        if len(retired) > max_retired:
            for instance in sorted(retired, key=lambda o: o.latest_stamp)[: len(retired) - max_retired]:
                del self.objects[instance.instance_id]
                evicted.append(instance.instance_id)
        return evicted

    def shift_stamps(self, offset: float) -> None:
        """Add ``offset`` seconds to every stored timestamp (clock-epoch rebase, see
        SemanticMappingPipeline.load): latest/first-seen/geometry/match stamps and
        the trajectory, so ages and orderings between instances are preserved."""
        if offset == 0:
            return
        for obj in self.objects.values():
            obj.first_seen_stamp += offset
            obj.latest_stamp += offset
            if obj.geometry_stamp is not None:
                obj.geometry_stamp += offset
            obj.match_stamps = [stamp + offset for stamp in obj.match_stamps]
            obj.geometry_match_stamps = [stamp + offset for stamp in obj.geometry_match_stamps]
            obj.motion_tracks.clear()
            obj.obb_state = persistent_obb.shift_stamps(obj.obb_state,offset)
            obj.trajectory = [(stamp + offset, center, status) for stamp, center, status in obj.trajectory]

    def newest_stamp(self) -> float | None:
        """Newest timestamp stored anywhere in the map, or None for an empty map."""
        stamps = [s for obj in self.objects.values()
                  for s in (obj.latest_stamp, obj.first_seen_stamp, obj.geometry_stamp,
                            *(t[0] for t in obj.trajectory[-1:])) if s is not None]
        return max(stamps, default=None)

    def active_objects(self) -> list[ObjectInstance]:
        return [obj for obj in self.objects.values() if obj.status == ObjectStatus.ACTIVE]
