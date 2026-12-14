"""Full-cloud geometric regions with optional, visibility-tested camera labels.

This path has no detector, learned embedding, model download, or network client.
Geometry is defined by world-frame voxels, never by a camera's field of view.
Region IDs identify connected surfaces; they are not semantic object identities.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from semantic_mapping import native
from semantic_mapping.geometry_utils import GROUND_SURFACE_LABELS, fit_ground_plane, pack_voxel_keys, splat_depth_buffer
from semantic_mapping.types import CameraIntrinsics, Detection2D

UNKNOWN, DIRECT, PROPAGATED = 0, 1, 2


@dataclass
class DenseCloudConfig:
    input_mode: str = "snapshot"
    voxel_size: float = 0.05
    neighbor_radius: float = 0.15
    normal_radius: float = 0.20
    max_neighbors: int = 24
    normal_angle_deg: float = 25.0
    plane_tolerance: float = 0.04
    min_region_voxels: int = 4
    max_map_voxels: int = 500_000
    chunk_size: int = 4096
    # Threads for neighbour searches and the surface graph, the bulk of
    # segmentation time; -1 uses every core. Results do not depend on it.
    # Lower it to leave cores for other processes on the robot.
    workers: int = -1
    # Build the surface graph with the compiled supermap_kernels package when
    # it is installed (semantic_mapping.native); NumPy/SciPy otherwise. The
    # two agree except where equally distant neighbours tie for the k-th place.
    native_kernels: bool = True
    camera_depth_tolerance: float = 0.05
    max_camera_time_delta: float = 0.20
    min_camera_score: float = 0.5
    label_propagation_radius: float = 0.0
    label_ttl_sec: float = 0.0
    allow_yoloe_labels: bool = False
    # Occlusion through sparse LiDAR (review C5). Each projected point covers a
    # square of this half-width (f*r/z pixels, capped) in the z-buffer,
    # a point is hidden when another point's footprint is more than
    # camera_splat_occlusion_gap metres in front of it. 0 radius disables it.
    camera_splat_radius: float = 0.05
    camera_max_splat_pixels: int = 8
    camera_splat_occlusion_gap: float = 0.30
    # Per-mask foreground layer: in-mask points are sorted by depth and cut at
    # the first gap larger than max(mask_depth_gap, mask_depth_gap_ratio*depth);
    # only the nearest layer with >= mask_min_layer_points points takes the
    # label, so background seen "through" a mask stays unknown. 0 gap disables.
    mask_depth_gap: float = 1.0
    mask_depth_gap_ratio: float = 0.25
    mask_min_layer_points: int = 3
    # A mask bleeds onto the ground at an object's base, and a spinning
    # LiDAR's ground rings there are nearer than the object: without this the
    # label lands on the ring in front of the object and slides along with the
    # sensor. Visible points less than ground_clearance above the local ground
    # (world z up, fitted around the mask) do not take a mask's label when at
    # least mask_min_layer_points of its points stand above it. Masks of
    # ground_surface_labels, masks with no fitted ground below the camera and
    # masks lying flat on the ground keep their ground points.
    ground_exclusion: bool = True
    ground_clearance: float = 0.15
    ground_max_slope: float = 0.25
    ground_context_px: int = 20
    ground_surface_labels: list = field(default_factory=lambda: list(GROUND_SURFACE_LABELS))
    # Bound on distinct semantic labels in one map (untrusted annotations, C28).
    max_labels: int = 1024
    # Re-segment only voxels near changed geometry (P2); falls back to a full
    # pass when most of the map changed.
    incremental_segmentation: bool = True
    # Independent bound on original returns used for corrected scan maps.
    # Snapshot maps and ordinary unanchored accumulators retain no archive.
    max_history_points: int = 120_000_000

    def __post_init__(self):
        for name in ("allow_yoloe_labels", "incremental_segmentation", "ground_exclusion", "native_kernels"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.input_mode not in {"snapshot", "scan"}:
            raise ValueError("input_mode must be snapshot or scan")
        for name in ("voxel_size", "neighbor_radius", "normal_radius", "plane_tolerance",
                     "camera_depth_tolerance", "ground_clearance", "ground_max_slope"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("max_camera_time_delta", "label_propagation_radius", "label_ttl_sec",
                     "camera_splat_radius", "camera_splat_occlusion_gap", "mask_depth_gap",
                     "mask_depth_gap_ratio"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("max_neighbors", "min_region_voxels", "max_map_voxels", "chunk_size",
                     "camera_max_splat_pixels", "mask_min_layer_points", "max_labels", "max_history_points"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_history_points >= 2**31:
            raise ValueError("max_history_points must fit signed 32-bit row indices")
        if not isinstance(self.workers, int) or isinstance(self.workers, bool) \
                or not (self.workers == -1 or self.workers >= 1):
            raise ValueError("workers must be -1 (all cores) or a positive integer")
        if not isinstance(self.ground_context_px, int) or isinstance(self.ground_context_px, bool) \
                or self.ground_context_px < 0:
            raise ValueError("ground_context_px must be a nonnegative integer")
        if isinstance(self.ground_surface_labels, str) or not all(
                isinstance(label, str) for label in self.ground_surface_labels):
            raise ValueError("ground_surface_labels must be a list of strings")
        if self.max_neighbors < 3:
            raise ValueError("max_neighbors must be at least 3")
        if not math.isfinite(self.normal_angle_deg) or not 0 < self.normal_angle_deg < 90:
            raise ValueError("normal_angle_deg must be in (0, 90)")
        if not math.isfinite(self.min_camera_score) or not 0 <= self.min_camera_score <= 1:
            raise ValueError("min_camera_score must be in [0, 1]")


def rigid_transform(value: np.ndarray) -> np.ndarray:
    transform = np.asarray(value, dtype=np.float64)
    if native.pose_kernels is not None:
        if not native.pose_kernels.is_rigid_transform(transform):
            raise ValueError("pose must be a finite, rigid world-from-sensor 4x4 transform")
        return transform
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-5)):
        raise ValueError("pose must be a finite, rigid world-from-sensor 4x4 transform")
    return transform


@dataclass
class CameraLabels:
    stamp: float
    intrinsics: CameraIntrinsics
    T_world_from_camera: np.ndarray
    detections: list[Detection2D] = field(default_factory=list)
    depth: np.ndarray | None = None
    source: str = "manual"

    def validate(self, *, allow_yoloe=False):
        if self.source != "manual" and not (allow_yoloe and self.source == "yoloe"):
            raise ValueError("only manual camera annotations are enabled unless YOLOE is explicitly allowed")
        if not math.isfinite(self.stamp):
            raise ValueError("camera stamp must be finite")
        rigid_transform(self.T_world_from_camera)
        intr = self.intrinsics
        if (not np.isfinite([intr.fx, intr.fy, intr.cx, intr.cy]).all()
                or min(intr.fx, intr.fy) <= 0
                or not isinstance(intr.width, (int, np.integer))
                or not isinstance(intr.height, (int, np.integer))
                or min(intr.width, intr.height) <= 0):
            raise ValueError("invalid camera intrinsics")
        shape = (intr.height, intr.width)
        if self.depth is not None and np.asarray(self.depth).shape != shape:
            raise ValueError("camera depth must match the calibrated image dimensions")
        for detection in self.detections:
            if not detection.label.strip() or detection.label == "unknown":
                raise ValueError("annotations must name a nonempty semantic class")
            if not math.isfinite(detection.score) or not 0 <= detection.score <= 1:
                raise ValueError("annotation score must be in [0, 1]")
            if detection.mask is None:
                raise ValueError("camera annotations require masks; a box alone does not establish membership")
            detection.validate_mask(shape)


@dataclass
class CloudResult:
    stamp: float
    points_world: np.ndarray
    valid: np.ndarray
    region_ids: np.ndarray
    semantic_ids: np.ndarray
    confidence: np.ndarray
    label_source: np.ndarray
    camera_visible: np.ndarray
    labels: dict[int, str]
    map_points_world: np.ndarray
    map_region_ids: np.ndarray
    map_semantic_ids: np.ndarray
    map_confidence: np.ndarray
    map_label_source: np.ndarray
    stats: dict


def _cell_keys(cells):
    return np.ascontiguousarray(cells, dtype=np.int64).view(
        np.dtype([("x", "<i8"), ("y", "<i8"), ("z", "<i8")])).reshape(-1)


def _unique_cells(cells, return_index=False, return_inverse=False):
    """``np.unique(cells, axis=0, ...)`` for (N, 3) integer cells: the same sorted
    rows, first-occurrence indices and inverse, through one packed int64 key
    per cell when the cells fit (several times faster on a large cloud)."""
    keys = pack_voxel_keys(cells)
    if keys is None:
        return np.unique(cells, axis=0, return_index=return_index, return_inverse=return_inverse)
    _, index, inverse = np.unique(keys, return_index=True, return_inverse=True)
    unique = np.asarray(cells, dtype=np.int64).reshape(-1, 3)[index]
    extra = ((index,) if return_index else ()) + ((inverse.reshape(-1),) if return_inverse else ())
    return (unique, *extra) if extra else unique


def _unique_pairs(first, second, return_counts=False):
    """``np.unique(np.column_stack([first, second]), axis=0)`` for non-negative
    integer columns (voxel/component/region/label indices), as one 1-D unique of
    ``first * (max(second) + 1) + second`` keys: same rows, order and counts."""
    first, second = np.asarray(first, dtype=np.int64), np.asarray(second, dtype=np.int64)
    base = int(second.max()) + 1 if second.size else 1
    keys = np.unique(first * base + second, return_counts=return_counts)
    pairs = np.column_stack(np.divmod(keys[0] if return_counts else keys, base))
    return (pairs, keys[1]) if return_counts else pairs


def _cell_match(old, new, *, use_native=True):
    """Indices of identical cells in two lexicographically sorted unique arrays."""
    if not len(old) or not len(new):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    kernels = native.voxel_kernels if use_native else None
    if kernels is not None and hasattr(kernels, "match_voxel_cells"):
        return kernels.match_voxel_cells(np.asarray(old,dtype=np.int64),np.asarray(new,dtype=np.int64))
    old_keys, new_keys = pack_voxel_keys(old), pack_voxel_keys(new)
    if old_keys is None or new_keys is None:
        old_keys, new_keys = _cell_keys(old), _cell_keys(new)
    index = np.searchsorted(old_keys, new_keys)
    current = np.flatnonzero(index < len(old_keys))
    current = current[old_keys[index[current]] == new_keys[current]]
    return index[current], current


def _prepare_voxel_scan_reference(points, old_cells, old_points, voxel_size, accumulate, capacity):
    """Reference sorting/representatives/merge; world coordinates are authoritative."""
    finite = np.isfinite(points).all(axis=1)
    scaled = np.floor(points[finite]/voxel_size)
    if scaled.size and np.max(np.abs(scaled)) >= 2**62:
        raise ValueError("cloud coordinates exceed voxel index range")
    cells, representative, inverse = _unique_cells(scaled.astype(np.int64), return_index=True, return_inverse=True)
    current_points = points[finite][representative]
    if accumulate:
        all_cells = _unique_cells(np.concatenate([old_cells, cells]))
    else:
        all_cells = cells
    if len(all_cells) > capacity:
        raise ValueError(f"map needs {len(all_cells)} voxels; max_map_voxels={capacity}; no points were silently cropped")
    old, new = _cell_match(old_cells, all_cells, use_native=False)
    cloud_cell, map_cell = _cell_match(cells, all_cells, use_native=False)
    new_points = np.empty((len(all_cells), 3), np.float64)
    new_points[new] = old_points[old]
    new_points[map_cell] = current_points[cloud_cell]
    to_map = np.empty(len(cells), np.int64)
    to_map[cloud_cell] = map_cell
    input_map = np.full(len(points), -1, np.int64)
    input_map[finite] = to_map[inverse]
    return all_cells,new_points,old,new,map_cell,input_map


def transform_world_points(xyz, transform, *, use_native=True):
    """Retain the FP64 world transform, invalid rows and original point order."""
    if use_native and xyz.dtype == np.float64 and transform.dtype == np.float64:
        mode = native.dot_mode()
        if mode is not None:
            result = native.kernels.transform_xyz(xyz, transform, mode, True, defer_single=True)
            if result is not None:
                return result
    points = xyz.copy()
    finite = np.isfinite(points).all(axis=1)
    points[finite] = points[finite] @ transform[:3, :3].T + transform[:3, 3]
    return points


def prepare_voxel_scan(points, old_cells, old_points, config):
    """Index a scan without mutating old map state, including capacity failure."""
    kernels = native.voxel_kernels if config.native_kernels else None
    args = (points, old_cells, old_points, config.voxel_size, config.input_mode == "scan", config.max_map_voxels)
    if kernels is not None and hasattr(kernels, "prepare_voxel_scan"):
        return kernels.prepare_voxel_scan(*args)
    return _prepare_voxel_scan_reference(*args)


def rebin_corrected_voxels(points, confidence, label_stamp, raw, config):
    """Keep one aligned evidence record for each occupied corrected cell."""
    if (config.native_kernels and native.voxel_kernels is not None
            and hasattr(native.pose_kernels, "rebin_corrected_voxels")
            and confidence.dtype == np.float32):
        return native.pose_kernels.rebin_corrected_voxels(points, confidence, label_stamp,
                                                           raw, config.voxel_size)
    scaled = np.floor(points / config.voxel_size)
    finite = np.isfinite(raw).all(axis=1)
    raw_scaled = np.floor(raw[finite] / config.voxel_size)
    if (not np.isfinite(scaled).all() or (scaled.size and np.max(np.abs(scaled)) >= 2**62)
            or (raw_scaled.size and np.max(np.abs(raw_scaled)) >= 2**62)):
        raise ValueError("corrected geometry exceeds voxel index range")
    if not np.isfinite(confidence).all() or np.isnan(label_stamp).any():
        raise ValueError("invalid corrected voxel evidence")
    cells, inv = _unique_cells(scaled.astype(np.int64), return_inverse=True)
    if len(points):
        order = np.lexsort((np.arange(len(points)), -label_stamp, -confidence, inv))
        winners = order[np.r_[True, np.diff(inv[order]) != 0]]
    else:
        winners = np.empty(0, np.int64)
    input_cells, raw_inverse = _unique_cells(raw_scaled.astype(np.int64), return_inverse=True)
    input_old, input_new = _cell_match(input_cells, cells, use_native=config.native_kernels)
    to_map = np.full(len(input_cells), -1, np.int64)
    to_map[input_old] = input_new
    input_map = np.full(len(raw), -1, np.int64)
    input_map[finite] = to_map[raw_inverse]
    return cells, winners, input_map


def _kernels(config):
    """The compiled kernels when installed and enabled, else None (NumPy/SciPy)."""
    return native.kernels if config.native_kernels else None


def _surface_normals(points, tree, index, config):
    """PCA normals and a planarity flag for ``points[index]``."""
    kernels = _kernels(config)
    if kernels is not None:
        return kernels.surface_normals(points, index, config.normal_radius, config.max_neighbors, config.workers)
    n = len(points)
    normals = np.zeros((len(index), 3), dtype=np.float64)
    reliable = np.zeros(len(index), dtype=bool)
    k = min(n, config.max_neighbors)
    for start in range(0, len(index), config.chunk_size):
        stop = min(start+config.chunk_size, len(index))
        distances, indices = tree.query(points[index[start:stop]], k=list(range(1, k+1)),
                                        distance_upper_bound=config.normal_radius, workers=config.workers)
        good = np.isfinite(distances)
        count = good.sum(axis=1)
        neighbors = points[np.minimum(indices, n-1)]
        neighbors -= neighbors[:, :1].copy()
        mean = (neighbors*good[..., None]).sum(axis=1)/np.maximum(count, 1)[:, None]
        centered = (neighbors-mean[:, None])*good[..., None]
        covariance = np.einsum("nki,nkj->nij", centered, centered)/np.maximum(count, 1)[:, None, None]
        values, vectors = np.linalg.eigh(covariance)
        normals[start:stop] = vectors[:, :, 0]
        reliable[start:stop] = ((count >= 3) & (values[:, 1] > 1e-10)
                                & (values[:, 0] <= 0.1*np.maximum(values.sum(axis=1), 1e-12)))
    return normals, reliable


def _surface_edges(points, tree, normals, reliable, index, config):
    """Kept smooth-surface graph edges whose first endpoint is in ``index``."""
    cosine = math.cos(math.radians(config.normal_angle_deg))
    kernels = _kernels(config)
    if kernels is not None:
        return kernels.surface_edges(points, normals, reliable, index, config.neighbor_radius, config.max_neighbors,
                                     cosine, config.plane_tolerance, config.workers)
    n = len(points)
    k = min(n, config.max_neighbors)
    rows, cols = [np.zeros(0, np.int32)], [np.zeros(0, np.int32)]
    for start in range(0, len(index), config.chunk_size):
        stop = min(start+config.chunk_size, len(index))
        chunk = index[start:stop]
        distance, neighbor = tree.query(points[chunk], k=list(range(1, k+1)),
                                        distance_upper_bound=config.neighbor_radius, workers=config.workers)
        row = np.broadcast_to(chunk[:, None], neighbor.shape)
        valid = np.isfinite(distance) & (neighbor != row)
        a, b = row[valid], neighbor[valid]
        smooth = reliable[a] & reliable[b]
        delta = points[b]-points[a]
        aligned = np.abs(np.einsum("ni,ni->n", normals[a], normals[b])) >= cosine
        flat_a = np.abs(np.einsum("ni,ni->n", normals[a], delta)) <= config.plane_tolerance
        flat_b = np.abs(np.einsum("ni,ni->n", normals[b], delta)) <= config.plane_tolerance
        keep = ~smooth | (aligned & flat_a & flat_b)
        rows.append(a[keep].astype(np.int32)); cols.append(b[keep].astype(np.int32))
    return np.concatenate(rows), np.concatenate(cols)


def _surface_components(n, rows, cols, config):
    kernels = _kernels(config)
    if kernels is not None:
        component = kernels.connected_components(n, rows, cols)
    else:
        graph = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n, n)).tocsr()
        _, component = connected_components(graph, directed=False)
    sizes = np.bincount(component)
    keep = np.flatnonzero(sizes >= config.min_region_voxels)
    mapping = np.full(len(sizes), -1, dtype=np.int32)
    mapping[keep] = np.arange(len(keep), dtype=np.int32)
    return mapping[component]


@dataclass
class SurfaceGraph:
    """Cached per-voxel normals and graph edges, aligned with the map's voxel order."""
    points: np.ndarray
    normals: np.ndarray
    reliable: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    # Optional immutable C++ persistent graph owner and prefiltered components.
    owner: object | None = None
    components: np.ndarray | None = None
    timing: dict | None = None

    @classmethod
    def empty(cls):
        return cls(np.empty((0, 3)), np.empty((0, 3)), np.empty(0, bool),
                   np.empty(0, np.int32), np.empty(0, np.int32))


def _native_surface_graph(kernels, points, normal_index, edge_index, normals, reliable, config):
    """_surface_normals for ``normal_index`` then _surface_edges for ``edge_index``
    from one compiled neighbour search; ``normals``/``reliable`` hold every other
    point's values. Same results as the two calls."""
    args = (points, normal_index, edge_index, config.normal_radius, config.neighbor_radius,
            config.max_neighbors, math.cos(math.radians(config.normal_angle_deg)),
            config.plane_tolerance, normals, reliable, config.workers)
    if getattr(kernels,"SURFACE_GRID_REUSE",False):
        return kernels.surface_graph(*args,reuse_grid=native.surface_grid_reuse)
    return kernels.surface_graph(*args)


def _persistent_kernels(config):
    kernels = native.persistent_kernels if config.native_kernels and config.input_mode == "scan" else None
    return kernels if kernels is not None and hasattr(kernels,"update_persistent_surface") else None


def _native_surface_view(owner, timing):
    xyz, normals, reliable, rows, cols, components = owner.arrays()
    return SurfaceGraph(xyz, normals, reliable, rows, cols, owner, components, timing)


def _surface_options(config):
    return (config.normal_radius, config.neighbor_radius, config.max_neighbors,
            math.cos(math.radians(config.normal_angle_deg)), config.plane_tolerance,
            config.min_region_voxels, config.workers)


def _native_persistent_graph(kernels, previous, points, old_index, new_index, config, max_dirty_fraction=.5, *, accelerator=None):
    args = (previous.owner if previous is not None else None, points, old_index, new_index,
            *_surface_options(config), max_dirty_fraction)
    # Older compiled extensions have the N3.1 signature without reuse_state.
    if hasattr(kernels, "advance_persistent_map"):
        args += (native.persistent_state,)
    if getattr(kernels, "PERSISTENT_GEOMETRY_ACCELERATOR", False):
        args += (accelerator if accelerator is not None else native.cuda_persistent_workspace(),
                 native.persistent_state and native.persistent_edge_runs)
    owner, incremental, dirty, timing = kernels.update_persistent_surface(*args)
    return _native_surface_view(owner, timing), {"incremental": incremental, "dirty_voxels": dirty}


def _map_kernels(config):
    kernels = _persistent_kernels(config)
    # Preserve the independent voxel-index reference ablation.
    return kernels if (native.persistent_state and native.voxel_kernels is not None
                       and hasattr(kernels, "advance_persistent_map")) else None


def graph_components(graph, config):
    return graph.components if graph.components is not None else _surface_components(len(graph.points),graph.rows,graph.cols,config)


def build_surface_graph(points: np.ndarray, config: DenseCloudConfig, *, accelerator=None) -> SurfaceGraph:
    n = len(points)
    persistent = _persistent_kernels(config)
    if persistent is not None:
        empty = np.empty(0,np.int64)
        return _native_persistent_graph(persistent,None,points,empty,empty,config,accelerator=accelerator)[0]
    if not n:
        return SurfaceGraph.empty()
    # This CUDA graph is exclusively the full-snapshot path. Wider
    # neighborhoods retain CPU semantics rather than truncate; persistent
    # scan geometry was dispatched above.
    if (config.native_kernels and config.input_mode == "snapshot" and config.max_neighbors <= 32
            and n <= np.iinfo(np.int32).max//32 and native.surface_backend == "cuda"):
        workspace = native.cuda_surface_workspace()
        if workspace is not None:
            graph = workspace.graph(points,config.normal_radius,config.neighbor_radius,config.max_neighbors,
                                    math.cos(math.radians(config.normal_angle_deg)),config.plane_tolerance)
            return SurfaceGraph(points,*graph)
    index = np.arange(n)
    kernels = _kernels(config)
    if kernels is not None:
        return SurfaceGraph(points, *_native_surface_graph(kernels, points, index, index, np.zeros((n, 3)),
                                                           np.zeros(n, bool), config))
    tree = cKDTree(points)
    normals, reliable = _surface_normals(points, tree, index, config)
    rows, cols = _surface_edges(points, tree, normals, reliable, index, config)
    return SurfaceGraph(points, normals, reliable, rows, cols)


def _within(points, seeds, radius, workers=1, kernels=None):
    """Mask of ``points`` within ``radius`` of any seed position."""
    if not len(seeds) or not len(points):
        return np.zeros(len(points), bool)
    if kernels is not None:
        return kernels.within(points, seeds, radius, workers)
    distance, _ = cKDTree(seeds).query(points, k=1, distance_upper_bound=radius, workers=workers)
    return np.isfinite(distance)


def update_surface_graph(previous: SurfaceGraph, old_index: np.ndarray, new_index: np.ndarray,
                         points: np.ndarray, config: DenseCloudConfig,
                         max_dirty_fraction: float = 0.5) -> tuple[SurfaceGraph, dict]:
    """Recompute normals and edges only near geometry that changed.

    ``old_index[i]`` in ``previous`` is the same voxel as ``new_index[i]`` in
    ``points``. A voxel's normal depends only on points within
    ``normal_radius`` and its edges only on points, normals and neighbour lists
    within ``neighbor_radius``, so everything outside those halos around
    added, moved and removed voxels is reused unchanged. Results equal a full
    rebuild except where k-nearest ties are broken differently.
    """
    n = len(points)
    persistent = _persistent_kernels(config)
    if persistent is not None and (previous.owner is not None or not len(previous.points)):
        return _native_persistent_graph(persistent,previous if previous.owner is not None else None,
                                        points,old_index,new_index,config,max_dirty_fraction)
    if not n or not len(previous.points):
        graph = build_surface_graph(points, config)
        return graph, {"incremental": False, "dirty_voxels": n}
    moved = np.any(previous.points[old_index] != points[new_index], axis=1)
    kept_old, kept_new = old_index[~moved], new_index[~moved]
    changed = np.ones(n, bool)
    changed[kept_new] = False
    # int32 like the stored edges (max_map_voxels < 2^31): remapping millions
    # of edges is memory-bound, so half-width indices halve its cost.
    old_to_new = np.full(len(previous.points), -1, np.int32)
    old_to_new[kept_old] = kept_new
    vanished = old_to_new < 0  # removed voxels plus the old position of moved ones
    seeds = np.concatenate([points[changed], previous.points[vanished]])
    kernels = _kernels(config)
    normal_dirty = changed | _within(points, seeds, config.normal_radius, config.workers, kernels)
    edge_dirty = normal_dirty | _within(points, np.concatenate([seeds, points[normal_dirty]]),
                                        config.neighbor_radius, config.workers, kernels)
    if edge_dirty.mean() > max_dirty_fraction:
        graph = build_surface_graph(points, config)
        return graph, {"incremental": False, "dirty_voxels": n}
    normals = np.zeros((n, 3))
    reliable = np.zeros(n, bool)
    normals[kept_new], reliable[kept_new] = previous.normals[kept_old], previous.reliable[kept_old]
    dirty = np.flatnonzero(normal_dirty)
    if kernels is not None:
        normals, reliable, fresh_rows, fresh_cols = _native_surface_graph(
            kernels, points, dirty, np.flatnonzero(edge_dirty), normals, reliable, config)
    else:
        tree = cKDTree(points)
        if len(dirty):
            normals[dirty], reliable[dirty] = _surface_normals(points, tree, dirty, config)
        fresh_rows, fresh_cols = _surface_edges(points, tree, normals, reliable, np.flatnonzero(edge_dirty), config)
    # Surviving edges, renumbered, except those of dirty voxels (rebuilt above), then the rebuilt ones.
    if kernels is not None:
        rows, cols = kernels.remap_edges(previous.rows, previous.cols, old_to_new, edge_dirty, fresh_rows, fresh_cols,
                                         config.workers)
    else:
        rows = old_to_new[previous.rows]
        cols = old_to_new[previous.cols]
        keep = (rows >= 0) & (cols >= 0)
        keep &= ~edge_dirty[rows]  # a removed row (-1) reads the last voxel, but keep already dropped it
        rows, cols = np.concatenate([rows[keep], fresh_rows]), np.concatenate([cols[keep], fresh_cols])
    graph = SurfaceGraph(points, normals, reliable, rows, cols)
    return graph, {"incremental": True, "dirty_voxels": int(edge_dirty.sum())}


def segment_surfaces(points: np.ndarray, config: DenseCloudConfig) -> np.ndarray:
    """Bounded-neighbor smooth-surface graph, computed in chunks on CPU."""
    n = len(points)
    if not n:
        return np.zeros(0, dtype=np.int32)
    graph = build_surface_graph(points, config)
    return graph_components(graph,config)


def foreground_layer(depths: np.ndarray, config: DenseCloudConfig) -> np.ndarray:
    """Mask of the nearest well-supported depth layer among one mask's points.

    Depths are split at gaps larger than ``max(mask_depth_gap,
    mask_depth_gap_ratio*depth)``. The nearest layer with at least
    ``mask_min_layer_points`` points wins (a lone noise return in front does
    not hide the object); if no layer is that large the nearest one is used.
    """
    keep = np.ones(len(depths), bool)
    if config.mask_depth_gap <= 0 or len(depths) < 2:
        return keep
    order = np.argsort(depths, kind="stable")
    ordered = depths[order]
    gap = np.diff(ordered) > np.maximum(config.mask_depth_gap, config.mask_depth_gap_ratio*ordered[:-1])
    layer = np.r_[0, np.cumsum(gap)]
    sizes = np.bincount(layer)
    supported = np.flatnonzero(sizes >= config.mask_min_layer_points)
    chosen = supported[0] if len(supported) else 0
    keep[order] = layer == chosen
    return keep


def ground_points(world: np.ndarray, u: np.ndarray, v: np.ndarray, mask: np.ndarray, camera_center: np.ndarray,
                  config: DenseCloudConfig, bounds=None, membership=None) -> np.ndarray | None:
    """Which of the points inside ``mask`` lie on the local ground, or None without one.

    ``world``/``u``/``v`` are the camera-visible points and their pixels. The
    ground is fitted (fit_ground_plane, world z up) to those in the mask's box
    grown by ``ground_context_px``, i.e. including the ground in front of and
    beside the object. A level fallback, or a "ground" that is not below the
    camera (a world frame that is not z up), is not a ground: None.
    """
    if bounds is None:
        from semantic_mapping.geometry_utils import mask_bounds
        bounds = mask_bounds(mask)
    if bounds is None:
        return None
    y0,y1,x0,x1 = bounds
    m = config.ground_context_px
    context = (u >= x0-m) & (u < x1+m) & (v >= y0-m) & (v < y1+m)
    plane, fitted = fit_ground_plane(world[context], config.ground_clearance, config.ground_max_slope,
                                     return_fitted=True)
    if not fitted:
        return None

    # Use the same FP64 operation order at clearance boundaries on all BLAS builds.
    def slope(p):
        return p[..., 0]*plane[0] + p[..., 1]*plane[1]

    if camera_center[2] <= slope(camera_center) + plane[2] + config.ground_clearance:
        return None
    inside = mask[v, u] if membership is None else membership
    height = world[inside, 2]-slope(world[inside])-plane[2]
    return height < config.ground_clearance


def reduce_camera_voxel_evidence(mapping, labels, scores, voxel_count, kernels=None):
    """Compact accepted voxel IDs, class IDs and max scores; reject any conflict."""
    if kernels is not None and hasattr(kernels, "reduce_voxel_evidence"):
        return kernels.reduce_voxel_evidence(mapping, labels, scores, voxel_count)
    selected = labels > 0
    map_index, labels, scores = mapping[selected], labels[selected], scores[selected]
    unique = _unique_pairs(map_index, labels)
    voxel, count = np.unique(unique[:, 0], return_counts=True)
    accepted = ~np.isin(map_index, voxel[count > 1])
    map_index, labels, scores = map_index[accepted], labels[accepted], scores[accepted]
    ids, first, inverse = np.unique(map_index, return_index=True, return_inverse=True)
    confidence = np.zeros(len(ids), dtype=np.float32)
    np.maximum.at(confidence, inverse, scores)
    return ids, labels[first], confidence


class DenseCloudPipeline:
    """Process authoritative map snapshots or accumulate registered scans.

    Missing camera coverage never deletes geometry or counts as a negative
    observation. Snapshot mode replaces the map's geometry; scan mode unions
    world voxels. A capacity error is explicit and leaves the previous state
    intact. Scan accumulation is for static mapping, without free-space carving.
    """

    def __init__(self, config: DenseCloudConfig | None = None):
        self.config = config or DenseCloudConfig()
        self.cells = np.empty((0, 3), np.int64)
        self.points = np.empty((0, 3), np.float64)
        self.capture_ids = np.empty(0, np.int64)
        self._input_capture_id = -1
        self._history = None
        self.regions = np.empty(0, np.int32)
        self.semantic = np.empty(0, np.int32)
        self.confidence = np.empty(0, np.float32)
        self.label_stamp = np.empty(0, np.float64)
        self.labels = {0: "unknown"}
        self._next_region = 1
        self.stamp = -math.inf
        self._input = np.empty((0, 3), np.float64)
        self._input_map = np.empty(0, np.int64)
        self._visible = np.empty(0, bool)
        self._last_camera = None
        self._annotation_sources = set()
        self._surface = SurfaceGraph.empty()
        self._native_map = None
        self._native_arrays = None
        self._persistent_workspace = None
        self.last_segmentation = {"incremental": False, "dirty_voxels": 0}

    @contextmanager
    def geometry_transaction(self):
        """Roll back a failed geometry update and its subsequent annotations.

        The caller holds the pipeline lock. Both geometry backends install new
        arrays before annotation, so retaining the previous references suffices
        for rollback. Only the vocabulary and source set grow in place. Keep
        the pipeline identity stable for callers that instrument its methods.
        """
        previous = vars(self).copy()
        try:
            self.labels = self.labels.copy()
            self._annotation_sources = self._annotation_sources.copy()
            yield
        except BaseException:
            self.__dict__ = previous
            raise

    @staticmethod
    def _compact_components(components):
        if len(components) and components.max() >= len(components):
            # Surface components are zero-based. A fresh registered scan
            # already has one-based region IDs, and a restored one can have
            # sparse IDs. Rank their distinct values in sorted order to
            # preserve overlap tie-breaking and bound the lookup table.
            valid = components >= 0
            compact = np.full(len(components), -1, dtype=np.int32)
            compact[valid] = np.unique(components[valid], return_inverse=True)[1]
            components = compact
        return components

    def _stable_regions(self, components, old_region):
        # Matching component overlaps is stateless and applies equally to
        # a registered snapshot and an accumulated scan.
        components = self._compact_components(components)
        persistent = native.persistent_kernels if self.config.native_kernels else None
        if persistent is not None and hasattr(persistent,"assign_stable_regions"):
            return persistent.assign_stable_regions(components,old_region,self._next_region)
        result = np.full(len(components), -1, dtype=np.int32)
        valid = components >= 0
        pairs_valid = valid & (old_region >= 0)
        assigned, used = {}, set()
        if pairs_valid.any():
            pairs, counts = _unique_pairs(components[pairs_valid], old_region[pairs_valid], return_counts=True)
            for index in np.argsort(-counts, kind="stable"):
                component, previous = map(int, pairs[index])
                if component not in assigned and previous not in used:
                    assigned[component] = previous
                    used.add(previous)
        next_region = self._next_region
        if not valid.any():
            return result, next_region
        # The new/unmatched regions are allocated in sorted component order
        # exactly as before, but without a Python loop for every small region.
        current = np.unique(components[valid])
        mapping = np.full(int(current[-1])+1, -1, dtype=np.int32)
        if assigned:
            keys = np.fromiter(assigned.keys(), dtype=np.int32)
            mapping[keys] = np.fromiter(assigned.values(), dtype=np.int32)
        missing = current[mapping[current] < 0]
        if next_region+len(missing) > np.iinfo(np.int32).max:
            raise OverflowError("region ID space exhausted; start a new map")
        mapping[missing] = np.arange(next_region,next_region+len(missing),dtype=np.int32)
        result[valid] = mapping[components[valid]]
        return result, next_region+len(missing)

    def _install_native_map(self, state, surface, arrays):
        """Publish one complete fixed-size native commit to the Python adapter."""
        (self.cells, self.capture_ids, self.regions, self.semantic, self.confidence,
         self.label_stamp, self._input_map) = arrays
        self.points, self._surface = surface.points, surface
        self._next_region = state.next_region
        self._native_map = state
        self._native_arrays = arrays

    def _graph_workspace(self):
        # The ROS executor can migrate callbacks between worker threads.
        # Keep one bounded device allocation per persistent pipeline, not
        # one per executor thread. Native transactions take an exclusive lease.
        if self._persistent_workspace is None and _persistent_kernels(self.config) is not None:
            self._persistent_workspace = native.new_cuda_persistent_workspace()
        return self._persistent_workspace

    def _advance_native_map(self, kernels, points, stamp, capture_id):
        previous = self._native_map
        current_arrays = (self.cells, self.capture_ids, self.regions, self.semantic,
                          self.confidence, self.label_stamp, self._input_map)
        # Preserve compatibility with callers that replace a Python array
        # rather than update the pinned evidence views in place.
        replaced = self._native_arrays is not None and any(
            current is not original for current, original in zip(current_arrays, self._native_arrays))
        if replaced or (previous is None and len(self.cells)):
            if self._surface.owner is None:
                return False
            previous = kernels.adopt_persistent_map(
                self._surface.owner, self.cells, self.capture_ids, self.regions,
                self.semantic, self.confidence, self.label_stamp, self._input_map,
                self._next_region, self.stamp)
        cfg = self.config
        args = (previous, points, cfg.voxel_size, cfg.max_map_voxels, *_surface_options(cfg),
                cfg.incremental_segmentation, capture_id, float(stamp), cfg.label_ttl_sec, self._next_region)
        if getattr(kernels, "PERSISTENT_GEOMETRY_ACCELERATOR", False):
            args += (self._graph_workspace(), native.persistent_edge_runs)
        state, incremental, dirty, timing = kernels.advance_persistent_map(*args)
        surface = _native_surface_view(state.graph, timing)
        arrays = state.arrays()
        visible = np.zeros(len(points), dtype=bool)
        self._install_native_map(state, surface, arrays)
        self.stamp, self._input_capture_id = float(stamp), capture_id
        self.last_segmentation = {"incremental": incremental, "dirty_voxels": dirty}
        self._input, self._visible, self._last_camera = points, visible, None
        return True

    def update(self, xyz: np.ndarray, stamp: float, T_world_from_cloud=None, *, return_result=True,
               capture_id=-1, capture_origin=None) -> CloudResult | None:
        if not math.isfinite(stamp) or stamp < self.stamp:
            raise ValueError("cloud timestamps must be finite and nondecreasing; reset after a clock jump")
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("cloud must have shape (N, 3)")
        transform = rigid_transform(np.eye(4) if T_world_from_cloud is None else T_world_from_cloud)
        history = self._history
        if self.config.input_mode == "scan" and (capture_id >= 0 or history is not None):
            from semantic_mapping.scan_history import ScanHistory
            history = (history or ScanHistory()).append(self, xyz, transform, capture_id, capture_origin)
        points = transform_world_points(xyz, transform, use_native=self.config.native_kernels)
        map_kernels = _map_kernels(self.config)
        if map_kernels is not None and self._advance_native_map(map_kernels, points, stamp, capture_id):
            if history is not None:
                self._history = history.watch(self)
            return self.result() if return_result else None
        all_cells, new_points, old, new, map_cell, input_map = prepare_voxel_scan(
            points, self.cells, self.points, self.config)
        persistent = _persistent_kernels(self.config)
        metadata = None
        if persistent is not None and hasattr(persistent,"remap_voxel_metadata"):
            metadata = persistent.remap_voxel_metadata(len(all_cells),old,new,map_cell,
                self.capture_ids,self.regions,self.semantic,self.confidence,self.label_stamp,
                capture_id,float(stamp),self.config.label_ttl_sec)
            captures,old_regions,semantic,confidence,label_stamp = metadata
        else:
            captures = np.full(len(all_cells), -1, np.int64)
            captures[new] = self.capture_ids[old]
            captures[map_cell] = capture_id
            old_regions = np.full(len(all_cells), -1, np.int32)
            old_regions[new] = self.regions[old]
        if self.config.incremental_segmentation:
            surface, segmentation = update_surface_graph(self._surface, old, new, new_points, self.config)
        else:
            surface = build_surface_graph(new_points, self.config)
            segmentation = {"incremental": False, "dirty_voxels": len(new_points)}
        components = graph_components(surface,self.config)
        regions, next_region = self._stable_regions(components, old_regions)
        if metadata is None:
            semantic = np.zeros(len(all_cells), np.int32)
            confidence = np.zeros(len(all_cells), np.float32)
            label_stamp = np.full(len(all_cells), -math.inf)
            semantic[new], confidence[new], label_stamp[new] = self.semantic[old], self.confidence[old], self.label_stamp[old]
            if self.config.label_ttl_sec > 0:
                stale = stamp > label_stamp + self.config.label_ttl_sec
                semantic[stale], confidence[stale] = 0, 0
        # Commit only after validation, capacity checks, and segmentation succeed.
        self.cells, self.points, self.regions = all_cells, surface.points, regions
        self.capture_ids = captures
        self._input_capture_id = capture_id
        self.semantic, self.confidence, self.label_stamp = semantic, confidence, label_stamp
        self._next_region, self.stamp = next_region, float(stamp)
        self._surface, self.last_segmentation = surface, segmentation
        self._native_map = None
        self._native_arrays = None
        self._input, self._input_map = points, input_map
        self._visible = np.zeros(len(points), dtype=bool)
        self._last_camera = None
        if history is not None:
            self._history = history.watch(self)
        return self.result() if return_result else None

    @property
    def history_points(self):
        return self._history.points if self._history is not None else 0

    def record_direct_evidence(self, sources):
        """Record only camera winners from this atomic observation."""
        if self._history is not None:
            self._history = self._history.observe(self, sources)

    def used_captures(self):
        """Include hidden returns. Their captures can reappear after a correction."""
        if self._history is not None:
            return np.unique(np.fromiter((s.capture for s in self._history.scans), dtype=np.int64))
        return np.unique(np.r_[self.capture_ids, self._input_capture_id])

    def apply_pose_corrections(self, deltas, *, placements=None) -> bool:
        """Reproject source returns in their own acquisition frames.

        Rebuild the surface graph in the corrected map grid and retain direct
        labels, confidence and capture provenance. If corrected representatives
        collide, choose the best direct evidence, then newest label stamp.
        No masks are re-inferred or counted as new evidence.
        """
        if not deltas:
            return False
        history = self._history
        if history is not None:
            if not any(scan.capture in deltas for scan in history.scans):
                return False
            history, arrays, raw = history.project(self, deltas, placements or {})
            cells, corrected, captures, semantic, confidence, label_stamp, prior, input_map = arrays
            if np.any(prior < 0):
                raise ValueError("a source return has no prior voxel")
        else:
            from semantic_mapping.pose_graph import apply_point_deltas
            points, changed = apply_point_deltas(self.points, self.capture_ids, deltas,
                                                 use_native=self.config.native_kernels)
            raw_delta = deltas.get(self._input_capture_id)
            if not changed and raw_delta is None:
                return False
            raw = self._input if raw_delta is None else transform_world_points(
                self._input, raw_delta, use_native=self.config.native_kernels)
            cells, prior, input_map = rebin_corrected_voxels(
                points, self.confidence, self.label_stamp, raw, self.config)
            corrected = points[prior]
            captures = self.capture_ids[prior]
            semantic, confidence, label_stamp = self.semantic[prior], self.confidence[prior], self.label_stamp[prior]
        surface = build_surface_graph(corrected, self.config, accelerator=self._graph_workspace())
        components = graph_components(surface,self.config)
        regions, next_region = self._stable_regions(components, self.regions[prior])
        map_kernels = _map_kernels(self.config)
        if map_kernels is not None and surface.owner is not None:
            state = map_kernels.adopt_persistent_map(surface.owner, cells, captures, regions,
                                                     semantic, confidence, label_stamp, input_map,
                                                     next_region, self.stamp)
            arrays = state.arrays()
            self._install_native_map(state, surface, arrays)
        else:
            # All calculations succeed before replacing the map and its provenance.
            self.cells, self.points, self.regions = cells, surface.points, regions
            self.capture_ids, self.semantic, self.confidence, self.label_stamp = captures, semantic, confidence, label_stamp
            self._surface, self._next_region = surface, next_region
            self._input_map, self._native_map, self._native_arrays = input_map, None, None
        self.last_segmentation = {"incremental": False, "dirty_voxels": len(corrected)}
        self._input = raw
        if history is not None:
            self._history = history.watch(self)
        return True

    def _cuda_projections(self, cameras):
        """Batch only validated current-scan camera inputs via a worker-owned workspace."""
        workspace = native.cuda_annotation_workspace() if self.config.native_kernels else None
        if workspace is None:
            return None
        poses = np.stack([camera.T_world_from_camera for camera in cameras])
        intrinsics = np.array([[c.intrinsics.fx,c.intrinsics.fy,c.intrinsics.cx,c.intrinsics.cy]
                               for c in cameras], dtype=np.float64)
        sizes = np.array([[c.intrinsics.width,c.intrinsics.height] for c in cameras], dtype=np.int32)
        args = (self._input,self._input_map,poses,intrinsics,sizes,
                self.config.camera_splat_radius,self.config.camera_max_splat_pixels,
                self.config.camera_depth_tolerance,self.config.camera_splat_occlusion_gap)
        if native.cuda_mask_association:
            from semantic_mapping.dense_cloud_io import packed_camera_masks
            packed = [packed_camera_masks(c,self.config.min_camera_score) for c in cameras]
            return workspace.project(*args,packed_masks=packed)
        return workspace.project(*args)

    def annotate(self, camera: CameraLabels, *, return_result=True, record_projection=False,
                 _projection=None, _compact_evidence=False) -> CloudResult | tuple | None:
        camera.validate(allow_yoloe=self.config.allow_yoloe_labels)
        if not math.isfinite(self.stamp):
            raise ValueError("a cloud must arrive before camera labels")
        if abs(camera.stamp-self.stamp) > self.config.max_camera_time_delta:
            raise ValueError("camera labels are stale or unsynchronized with the latest cloud")
        transform = np.asarray(camera.T_world_from_camera)
        intr = camera.intrinsics
        kernels = native.annotation_kernels if self.config.native_kernels else None
        if _projection is None:
            batch = self._cuda_projections([camera])
            _projection = batch[0] if batch is not None else None
        membership = None
        if _projection is not None:
            valid, v, u, depth, nearest, visible = _projection[:6]
            if len(_projection) == 7:
                membership = _projection[6]
        elif kernels is not None and hasattr(kernels, "project_annotation_cpu"):
            valid, v, u, depth, nearest, visible = kernels.project_annotation_cpu(
                self._input, self._input_map, transform, intr.fx, intr.fy, intr.cx, intr.cy,
                intr.width, intr.height, self.config.camera_splat_radius, self.config.camera_max_splat_pixels,
                self.config.camera_depth_tolerance, self.config.camera_splat_occlusion_gap)
        else:
            valid = np.flatnonzero(self._input_map >= 0)
            # Inverse of a rigid world-from-camera transform, without mutating inputs.
            cam = (self._input[valid]-transform[:3, 3]) @ transform[:3, :3]
            front = cam[:, 2] > 1e-6
            valid, cam = valid[front], cam[front]
            with np.errstate(over="ignore", invalid="ignore"):
                u = np.round(intr.fx*cam[:, 0]/cam[:, 2]+intr.cx)
                v = np.round(intr.fy*cam[:, 1]/cam[:, 2]+intr.cy)
            # Pixel centres are integer coordinates: round, not floor.
            inside = (u >= 0) & (u < intr.width) & (v >= 0) & (v < intr.height)
            valid, depth = valid[inside], cam[inside, 2]
            u, v = u[inside].astype(np.int64), v[inside].astype(np.int64)
            pixel = v*intr.width+u
            depth_buffer = np.full(intr.width*intr.height, np.inf)
            np.minimum.at(depth_buffer, pixel, depth)
            nearest = depth_buffer[pixel]
            visible = depth <= nearest+self.config.camera_depth_tolerance
            # A footprint keeps background returns behind sparse foreground
            # samples from looking visible to the displaced camera.
            splat = splat_depth_buffer(u, v, depth, max(intr.fx, intr.fy), intr.width, intr.height,
                                       self.config.camera_splat_radius, self.config.camera_max_splat_pixels)
            visible &= depth <= splat[pixel]+max(self.config.camera_depth_tolerance,
                                                 self.config.camera_splat_occlusion_gap)
        # Shared pre-splat projection for the other comparison consumers. Their
        # near-plane and visibility policy remains separate from SuperMap's.
        self.pixel_projection = ((valid, v, u, depth.copy(), nearest) if record_projection else None)
        if camera.depth is not None:
            measured = np.asarray(camera.depth)[v, u]
            visible &= (np.isfinite(measured) & (measured > 0)
                        & (np.abs(depth-measured) <= self.config.camera_depth_tolerance))
        label_lookup = {label: ident for ident, label in self.labels.items()}
        new_labels = dict(self.labels)
        assigned = []
        for detection_index, detection in enumerate(camera.detections):
            if detection.score < self.config.min_camera_score:
                continue
            label = label_lookup.get(detection.label)
            if label is None:
                if len(new_labels) >= self.config.max_labels:
                    raise ValueError(f"label vocabulary is full (max_labels={self.config.max_labels})")
                label = len(new_labels)
                new_labels[label] = detection.label
                label_lookup[detection.label] = label
            assigned.append((detection_index, detection, label))

        cfg = self.config
        center = transform[:3, 3]
        evidence = None
        if native.native_mask_evidence and hasattr(kernels, "camera_mask_evidence"):
            # Keep the original detection indices. Low-score detections still
            # occupy their slots in the packed per-pixel CUDA membership.
            records = [(i, label, det.score, det.mask,
                        det.mask_bounds() if cfg.ground_exclusion and det.label not in cfg.ground_surface_labels
                        else None) for i, det, label in assigned] if len(valid) else []
            evidence = kernels.camera_mask_evidence(
                self._input, self._input_map, len(self.cells), valid, v, u, depth, visible, membership,
                records, center, intr.width, intr.height, cfg.ground_context_px, cfg.ground_clearance,
                cfg.ground_max_slope, cfg.mask_depth_gap, cfg.mask_depth_gap_ratio, cfg.mask_min_layer_points)
        if evidence is None:
            evidence = self._mask_evidence_reference(
                valid, v, u, depth, visible, membership, assigned, center, kernels)
        map_index, labels, scores, visible_points = evidence
        visible_points = visible_points.view(np.bool_)
        # Compact batch evidence is staged without clearing/writing the map.
        # Its timestamp is reconciled after all camera votes, just like the
        # old scratch-array batch path initialized with -inf stamps.
        if not _compact_evidence:
            current = camera.stamp >= self.label_stamp[map_index]
            map_index, labels, scores = map_index[current], labels[current], scores[current]
            self.semantic[map_index] = labels
            self.confidence[map_index] = scores
            self.label_stamp[map_index] = camera.stamp
        self.labels, self._visible, self._last_camera = new_labels, visible_points, float(camera.stamp)
        self._annotation_sources.add(camera.source)
        if _compact_evidence:
            return map_index, labels, scores, visible_points
        return self.result() if return_result else None

    def _mask_evidence_reference(self, valid, v, u, depth, visible, membership, assigned, center, kernels):
        """Apply the same ground, depth and conflict policy to visible projected points."""
        if membership is not None:
            membership = membership[visible]
        valid, u, v, depth = valid[visible], u[visible], v[visible], depth[visible]
        visible_points = np.zeros(len(self._input), dtype=bool)
        visible_points[valid] = True
        point_label = np.zeros(len(valid), np.int32)
        point_score = np.zeros(len(valid), np.float32)
        conflicted = np.zeros(len(valid), bool)
        visible_world = None
        for detection_index, detection, label in assigned:
            selected = (detection.mask[v, u] if membership is None else
                        (membership & (np.uint64(1) << np.uint64(detection_index))) != 0)
            inside = np.flatnonzero(selected)
            if len(inside) and self.config.ground_exclusion \
                    and detection.label not in self.config.ground_surface_labels:
                if visible_world is None:
                    visible_world = self._input[valid]
                ground = ground_points(visible_world, u, v, detection.mask, center, self.config,
                                       bounds=detection.mask_bounds(), membership=selected)
                if ground is not None and np.count_nonzero(~ground) >= self.config.mask_min_layer_points:
                    selected[inside[ground]] = False
                    inside = inside[~ground]
            if len(inside):
                # Only the mask's foreground depth layer is the object.
                selected[inside[~foreground_layer(depth[inside], self.config)]] = False
            # Overlapping classes are ambiguous regardless of detection order.
            conflicted |= selected & (point_label != 0) & (point_label != label)
            selected &= (point_label == 0) | (point_label == label)
            point_label[selected] = label
            point_score[selected] = np.maximum(point_score[selected], detection.score)
        point_label[conflicted], point_score[conflicted] = 0, 0
        map_index, labels, scores = reduce_camera_voxel_evidence(
            self._input_map[valid],point_label,point_score,len(self.cells),kernels)
        return map_index, labels, scores, visible_points

    def _output_arrays(self):
        kernels = _kernels(self.config)
        if (native.native_output and hasattr(kernels, "dense_output") and self.points.dtype == np.float64
                and self.semantic.dtype == self.regions.dtype == np.int32 and self.confidence.dtype == np.float32):
            return kernels.dense_output(
                self.points, self.regions, self.semantic, self.confidence, self.label_stamp,
                self._input_map, self._visible, self._last_camera, self.config.label_propagation_radius,
                self.config.workers)

        semantic, confidence = self.semantic.copy(), self.confidence.copy()
        source = np.where(semantic > 0, DIRECT, UNKNOWN).astype(np.uint8)
        radius = self.config.label_propagation_radius
        if radius > 0:
            # Nearest direct evidence, in the same current geometric region.
            # Propagated evidence is never stored or used as a new propagation seed.
            seeds = np.flatnonzero((semantic > 0) & (self.regions >= 0))
            target = np.flatnonzero((semantic == 0) & (self.regions >= 0))
            if len(seeds) and len(target):
                # A fourth coordinate separates regions by more than the
                # search radius. Distances within a region remain Euclidean.
                def regional_points(indices):
                    return np.column_stack((self.points[indices], self.regions[indices].astype(float) * (2 * radius)))

                tree = cKDTree(regional_points(seeds))
                queries = regional_points(target)
                distances, indices = tree.query(queries, k=2, workers=self.config.workers)
                distance, nearest = distances[:, 0], indices[:, 0]
                # cKDTree does not guarantee which equidistant row wins.
                # Resolve only exact in-range ties, including >2-way ties,
                # by first map index as in the native per-region trees.
                for i in np.flatnonzero((distance <= radius) & (distance == distances[:, 1])):
                    candidates = np.asarray(tree.query_ball_point(
                        queries[i], np.nextafter(distance[i], np.inf)), dtype=np.int64)
                    if not len(candidates):
                        continue
                    d = np.linalg.norm(tree.data[candidates] - queries[i], axis=1)
                    nearest[i] = candidates[d == d.min()].min()
                in_range = (distance <= radius) & (nearest < len(seeds))
                target, seed, distance = target[in_range], seeds[nearest[in_range]], distance[in_range]
                keep = self.regions[seed] == self.regions[target]
                target, seed, distance = target[keep], seed[keep], distance[keep]
                semantic[target] = semantic[seed]
                confidence[target] = confidence[seed]*(1-distance/radius)
                source[target] = PROPAGATED
        n = len(self._input)
        valid = self._input_map >= 0
        regions_out = np.full(n, -1, np.int32)
        semantics_out = np.zeros(n, np.int32)
        confidence_out = np.zeros(n, np.float32)
        source_out = np.zeros(n, np.uint8)
        index = self._input_map[valid]
        regions_out[valid], semantics_out[valid] = self.regions[index], semantic[index]
        confidence_out[valid], source_out[valid] = confidence[index], source[index]
        direct = self.semantic > 0
        retained = int((direct & (self.label_stamp < self._last_camera-1e-6)).sum()) if self._last_camera is not None else 0
        return (valid, regions_out, semantics_out, confidence_out, source_out, semantic, confidence, source,
                int(valid.sum()), len(np.unique(self.regions[self.regions >= 0])), int(self._visible.sum()),
                int(direct.sum()), retained, int((source == PROPAGATED).sum()))

    def result(self) -> CloudResult:
        (valid, regions_out, semantics_out, confidence_out, source_out, semantic, confidence, source,
         valid_count, region_count, visible_count, direct, retained, propagated) = self._output_arrays()
        stats = {"input_mode": self.config.input_mode, "input_points": len(self._input),
                 "valid_input_points": valid_count, "map_voxels": len(self.points),
                 "regions": region_count,
                 "camera_visible_points": visible_count,
                 "camera_stamp": self._last_camera,
                 "direct_labeled_voxels": direct,
                 "retained_camera_voxels": retained,
                 "propagated_voxels": propagated,
                 "pretrained_models": [], "annotation_sources": sorted(self._annotation_sources),
                 "segmentation_backend": "python" if _kernels(self.config) is None else "native",
                 "geometry_is_semantic_instances": False}
        return CloudResult(self.stamp, self._input.copy(), valid.view(np.bool_), regions_out,
                           semantics_out, confidence_out, source_out, self._visible.copy(),
                           dict(self.labels), self.points.copy(), self.regions.copy(), semantic,
                           confidence, source, stats)
