"""Shared data types for the SuperMap instance-layer and topological-layer pipeline."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from semantic_mapping.persistent_obb import ObbState
    from semantic_mapping.landmarks import LandmarkScan

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class ObjectStatus(str, Enum):
    """Lifecycle status of a mapped object instance, reported in the JSON schema."""

    ACTIVE = "active"
    """Currently observable and geometrically consistent."""

    OCCLUDED = "occluded"
    """Not currently observed but not yet confirmed removed (Sec. IV-B.1 re-activation)."""

    UNLOCALIZED = "unlocalized"
    """Recognized identity with a last-known location, but no trusted current 3D body."""

    DISAPPEARED = "disappeared"
    """Confirmed removed: geometric evidence contradicts continued existence (Eq. 9)."""

    TENTATIVE = "tentative"
    """Newly spawned track that has not yet accumulated enough evidence to confirm."""


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsics and image size."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass
class Detection2D:
    """A single 2D open-vocabulary detection for one frame."""

    bbox: np.ndarray
    """Image-space box [x1, y1, x2, y2] in pixels."""

    label: str
    score: float
    mask: np.ndarray | None = None
    """Optional (H, W) boolean instance mask, e.g. from SAM2."""

    embedding: np.ndarray | None = None
    """Optional open-vocabulary embedding (e.g. CLIP) for label-free matching."""

    track_id: int | None = None
    """Optional stable image-stream track identifier (not a global map ID)."""
    observed: bool = True
    """False when the mask is a short, motion-supported temporal continuation."""
    temporal_age: float = 0.0
    """Seconds since the detector last directly observed this track."""

    def mask_bounds(self) -> tuple[int, int, int, int] | None:
        """Rows ``[y1, y2)`` and columns ``[x1, x2)`` holding the mask's pixels (None for
        an empty mask; the mask must be set), computed once per mask array.

        Several stages crop to the mask, and each whole-image scan costs as
        much as the stage's own work on a small object. Masks are treated as
        read-only once attached: assigning a new array recomputes the bounds,
        writing into the attached one would not.
        """
        from semantic_mapping.geometry_utils import mask_bounds

        cached = self.__dict__.get("_mask_bounds")
        if cached is None or cached[0] is not self.mask:
            cached = (self.mask, mask_bounds(self.mask))
            self.__dict__["_mask_bounds"] = cached
        return cached[1]

    def packed_mask_runs(self) -> np.ndarray:
        """Canonical uint32 foreground spans; cache only immutable mask arrays.

        Mutable masks are encoded afresh so in-place edits never leave stale
        wire or GPU membership data. Replacing the mask invalidates the cache.
        """
        from semantic_mapping.dense_cloud_io import packed_mask_runs_array

        if self.mask is None:
            raise ValueError("a segmentation mask is required")
        cached = self.__dict__.get("_packed_mask_runs")
        if not self.mask.flags.writeable and cached is not None and cached[0] is self.mask:
            return cached[1]
        runs = packed_mask_runs_array(self.mask)
        if not self.mask.flags.writeable:
            runs.setflags(write=False)
            self.__dict__["_packed_mask_runs"] = (self.mask, runs)
        else:
            self.__dict__.pop("_packed_mask_runs", None)
        return runs

    def freeze_mask_runs(self):
        """Freeze a finalized observation before sharing it across workers."""
        if self.mask is None:
            raise ValueError("a segmentation mask is required")
        self.mask.setflags(write=False)
        return self.packed_mask_runs()

    def validate_mask(self, image_shape: tuple[int, int]) -> None:
        """Masks must address pixels in the original image, not a resized model input."""
        if self.mask is not None:
            if self.mask.shape != image_shape or self.mask.dtype != np.bool_:
                raise ValueError(
                    f"detection {self.label!r} needs a boolean mask of shape {image_shape}; "
                    f"got {self.mask.shape} with dtype {self.mask.dtype}")


@dataclass
class StampedPose:
    """A timestamped SE(3) world-from-body (or world-from-camera) pose."""

    stamp: float
    T_world_from_frame: np.ndarray
    """4x4 homogeneous transform."""


@dataclass
class Observation:
    """Synchronized per-frame input to the pipeline: Q_t = {C_t, D_t} plus pose P_t."""

    stamp: float
    pose: StampedPose
    intrinsics: CameraIntrinsics
    frame_id: int | None = None
    """Monotonic source-frame index, used by pre-baked detector backends."""

    rgb: np.ndarray | None = None
    depth: np.ndarray | None = None
    """Camera-frame depth image (H, W) in meters, aligned to ``intrinsics``. In
    live mode this is produced by rasterizing the synchronized LiDAR/point
    cloud into the camera frame; see ``node.py``."""

    detections: list[Detection2D] = field(default_factory=list)
    detections_evaluated: bool = True
    """False on geometry-only frames or failed/timed-out inference; [] alone means a completed empty result."""
    camera_id: str = ""
    """Optical stream identity; empty preserves single-camera tracking semantics."""
    capture_id: int = -1
    """In-memory pose graph provenance of the LiDAR observation; -1 is unanchored."""
    geometry_weight: float = 1.0
    """Reliability of the camera's instance mask for geometry membership/fusion."""
    landmark_scan: "LandmarkScan | None" = None
    """Optional qualified original scan data for independent O4 geometry review."""


@dataclass
class TrackKalmanState:
    """Hybrid tracklet state S_i(t) = [c_i, s_i, cdot_i] from Eq. (4)."""

    state: np.ndarray
    """6-vector [x, y, w, h, vx, vy] (image centroid, box size, image-plane velocity)."""

    covariance: np.ndarray
    """6x6 state covariance."""


@dataclass
class ObjectInstance:
    """An entry O_j_t of the global map M_t."""

    instance_id: int
    label_belief: dict[str, float]
    """Categorical belief P(L_j = c) over open-vocabulary labels, Eq. (10)."""

    points_world: np.ndarray
    """Fused world-frame point set backing the voxelized object volume, (N, 3)."""

    point_log_odds: np.ndarray
    """Per-point accumulated log-odds L(o_k | Q_1:t) from Eq. (8), shape (N,)."""

    bbox3d: np.ndarray
    """Axis-aligned world-frame box [xmin, ymin, zmin, xmax, ymax, zmax]."""

    status: ObjectStatus
    track: TrackKalmanState
    first_seen_stamp: float
    latest_stamp: float
    frames_since_seen: int = 0
    hits: int = 0
    points_contradicted: int = 0
    """Points pruned because geometric evidence contradicted them since the
    instance was last detected. Pruning removes the contradicted points, so
    without this count an object whose bulk has been ruled out but whose
    floor-contact points still coincide with the floor would look intact."""

    point_membership: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """Per-point log-odds that the point belongs to *this* instance (Sec. IV-B.4,
    "remove object points whose posterior belief is too small"), shape (N,).
    Geometric consistency (``point_log_odds``) only says a surface exists at the
    point; this says whether that surface is part of the object the detector
    keeps reporting -- it goes negative when the point is visible but keeps
    projecting outside the detected region, which is how background caught in
    a loose box gets pruned instead of inflating the object's 3D extent."""

    point_support: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """Per-point count of frames whose lifted detection points re-hit the point
    (ObjectMap bbox_min_support); only maintained when that option is on, and
    a length that disagrees with ``points_world`` means "one frame each"."""

    trajectory: list[tuple[float, np.ndarray, str]] = field(default_factory=list)
    """Temporal edge history E_t: (stamp, world centroid, status) samples tracing this
    instance's trajectory (Sec. IV-C), used for temporal-edge queries such as
    "where was this object before it disappeared"."""

    embedding: np.ndarray | None = None
    """Unit-norm running mean of the appearance descriptors of the detections
    fused into this instance (semantic_mapping.appearance); what lets the
    same physical object keep its ID after it disappears and turns up elsewhere."""

    embedding_count: int = 0
    missed_detection_frames: int = 0
    """Completed detector observations that did not match this object; geometry-only frames do not count."""
    geometry_stamp: float | None = None
    """Last accepted 3D measurement; a 2D-only match must not refresh geometry age."""
    geometry_hits: int = 0
    """Independent accepted 3D measurements of the current body, not 2D hits."""
    geometry_match_stamps: list[float] = field(default_factory=list)
    is_moving: bool = False
    """Adaptive moving-body state; always-dynamic classes are configured separately."""
    motion_tracks: dict = field(default_factory=dict)
    """Transient per-camera measurement motion evidence, cleared on pose corrections."""
    existence_log_odds: float = 0.0
    """Log-odds that this instance is a real object (ObjectMap existence_*): raised
    by score-weighted detections, lowered by frames in which the detector could
    have seen it and did not. Only maintained when existence_hit_gain > 0."""
    seen_through_frames: int = 0
    """Frames since the last detection in which the part of this instance the
    depth could check was seen through (ObjectMap._count_seen_through); reset
    by a detection or a frame that confirms the part it sees."""
    match_stamps: list[float] = field(default_factory=list)
    """Stamps of the most recent frames whose detection was fused into this
    instance (object_map.MATCH_HISTORY of them): two co-located instances that
    take turns being detected and are never detected in the same frame are one
    object under a flickering label (ObjectMap.merge_duplicates)."""

    # Transient acquisition provenance. It travels with the same point indices
    # through pruning and voxel deduplication. Existing persisted maps load
    # without anchors; session-aware persistence is a separate feature.
    point_capture: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    box_capture: int = -1
    box_corners: np.ndarray | None = None
    trajectory_capture: list[int] = field(default_factory=list)
    obb_state: "ObbState | None" = None
    """Optional O3 oriented-envelope extension; never used by AABB association."""

    def __getstate__(self):
        """Persist only the Python instance, never transient native handles."""
        return {name: value for name, value in self.__dict__.items()
                if name not in ("_record_state", "_record_views")}

    @property
    def label(self) -> str:
        if not self.label_belief:
            return "unknown"
        return max(self.label_belief.items(), key=lambda kv: kv[1])[0]

    @property
    def label_confidence(self) -> float:
        if not self.label_belief:
            return 0.0
        return max(self.label_belief.values())

    @property
    def center(self) -> np.ndarray:
        from semantic_mapping.geometry_utils import centroid

        return centroid(self.bbox3d)

    @property
    def mean_log_odds(self) -> float:
        if self.point_log_odds.size == 0:
            return 0.0
        return float(np.mean(self.point_log_odds))
