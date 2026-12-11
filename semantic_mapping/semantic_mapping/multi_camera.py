"""Visibility-tested multi-camera voting for one authoritative LiDAR scan."""
from dataclasses import dataclass
import numpy as np

from semantic_mapping import native


def vote_labels(labels, weights, unknown=0, *, use_native=True):
    """Weighted agreement over independent camera observations (K,N arrays).

    Unknown observations and nonpositive or nonfinite weights never vote.
    Ties are deterministic in camera order and
    the returned bitset identifies every agreeing source camera.
    """
    labels = np.asarray(labels)
    weights = np.asarray(weights, dtype=np.float32)
    if labels.ndim != 2 or weights.shape != labels.shape:
        raise ValueError("Expected matching camera-by-point label and weight arrays")
    k,n = labels.shape
    if k > 32:
        raise ValueError("camera source bitset supports at most 32 cameras")
    kernels = native.annotation_kernels if use_native else None
    # Preserve the general reference API and its reduction order for other
    # dtypes or larger camera sets. The operational comparison has four views.
    if (kernels is not None and hasattr(kernels, "vote_camera_labels_cpu") and k <= 4
            and labels.dtype == np.int32 and isinstance(unknown, (int, np.integer))
            and -(2**31) <= unknown < 2**31):
        return kernels.vote_camera_labels_cpu(labels, weights, int(unknown))
    winner = np.full(n,unknown,np.int32)
    best = np.zeros(n,np.float32)
    sources = np.zeros(n,np.uint32)
    eligible = (weights > 0) & np.isfinite(weights)
    for i in range(k):
        valid = (labels[i] != unknown) & eligible[i]
        agree = (labels == labels[i]) & eligible
        score = np.sum(np.where(agree,weights,0.),axis=0)
        change = valid & (score > best)
        if change.any():
            winner[change] = labels[i,change]
            best[change] = score[change]
            bits = np.sum(agree[:,change].astype(np.uint32) << np.arange(k,dtype=np.uint32)[:,None],axis=0)
            sources[change] = bits
    return winner,best,sources


@dataclass
class CameraEvidence:
    """Native per-camera voxel labels/visibility before combining cameras."""
    semantic: np.ndarray
    confidence: np.ndarray
    visible: np.ndarray
    stamp: float
    pixel_projection: tuple


def _fuse_compact(pipeline, cameras, projected, kernels, preserve_previous, return_evidence):
    """Stage current observations and apply only the winning voxel rows."""
    evidence, compact, visibility = [], [], []
    n = len(pipeline.cells)
    for i, (camera, reliability) in enumerate(cameras):
        index, labels, scores, visible = pipeline.annotate(
            camera, return_result=False, _compact_evidence=True,
            record_projection=return_evidence or not preserve_previous,
            _projection=projected[i] if projected is not None else None)
        compact.append((index, labels, scores, camera.stamp, reliability))
        visibility.append(visible)
        if return_evidence:
            ids = np.zeros(n, np.int32)
            confidence = np.zeros(n, np.float32)
            ids[index], confidence[index] = labels, scores
            evidence.append(CameraEvidence(ids, confidence, visible, camera.stamp, pipeline.pixel_projection))
    index, labels, scores, stamps, bits = kernels.fuse_camera_evidence(
        compact, n, pipeline.label_stamp if preserve_previous else None)
    sources = np.zeros(n, np.uint32)
    sources[index] = bits
    visible = np.logical_or.reduce(visibility)
    # Preserve the fixed-size buffers owned by a persistent map generation.
    if not preserve_previous:
        pipeline.semantic.fill(0)
        pipeline.confidence.fill(0)
        pipeline.label_stamp.fill(-np.inf)
    pipeline.semantic[index] = labels
    pipeline.confidence[index] = scores
    pipeline.label_stamp[index] = stamps
    pipeline._visible = visible
    pipeline._last_camera = max(camera.stamp for camera, _ in cameras)
    return evidence, sources


def _annotate_sparse_batch(pipeline, cameras, projected):
    """Vote only on observed voxel IDs; untouched historical evidence stays in place."""
    compact = []
    for i, (camera, _) in enumerate(cameras):
        compact.append(pipeline.annotate(camera, return_result=False, _compact_evidence=True,
            _projection=projected[i] if projected is not None else None))
    union = np.unique(np.concatenate([e[0] for e in compact]))
    sources = np.zeros(len(pipeline.cells), np.uint32)
    if len(union):
        shape = (len(cameras), len(union))
        ids, confidence = np.zeros(shape, np.int32), np.zeros(shape, np.float32)
        stamps = np.full(shape, -np.inf)
        for i, ((camera, _), (index, labels, scores, _visible)) in enumerate(zip(cameras, compact)):
            pos = np.searchsorted(union, index)
            ids[i, pos], confidence[i, pos], stamps[i, pos] = labels, scores, camera.stamp
        reliability = np.asarray([weight for _,weight in cameras],np.float32)[:,None]
        weights = confidence*reliability
        chosen, _, bits = vote_labels(ids, weights, use_native=pipeline.config.native_kernels)
        agrees = (ids == chosen) & (ids > 0) & (weights > 0)
        score = np.max(np.where(agrees,confidence,0.),axis=0)
        latest = np.max(np.where(agrees,stamps,-np.inf),axis=0)
        accepted = (chosen > 0) & (latest >= pipeline.label_stamp[union])
        index = union[accepted]
        pipeline.semantic[index], pipeline.confidence[index] = chosen[accepted], score[accepted]
        pipeline.label_stamp[index], sources[index] = latest[accepted], bits[accepted]
    pipeline._visible = np.logical_or.reduce([e[3] for e in compact])
    pipeline._last_camera = max(camera.stamp for camera,_ in cameras)
    return [], sources


def annotate_cameras(pipeline, cameras, *, preserve_previous=False, return_evidence=True):
    """Fuse multiple calibrated camera annotations on an already built surface graph.

    Each camera is independently projected by DenseCloudPipeline.annotate,
    including depth and foreground occlusion checks. Vote in voxel space
    rather than letting the last camera silently overwrite all previous ones.
    cameras: sequence of (CameraLabels, reliability weight).
    preserve_previous: retain unseen or more recent world-voxel evidence
    from prior snapshots/scans; use for persistent mapping, not fresh scans.
    return_evidence: false for callers needing only the retained map and
    source bits; persistent batches can then vote on sparse observed voxels.
    """
    cameras = list(cameras)
    if not cameras:
        return [], np.zeros(len(pipeline.cells),np.uint32)
    if len(cameras) > 32 or any(not np.isfinite(w) or not 0 < w <= 1 for _,w in cameras):
        raise ValueError("Expected at most 32 cameras with reliability in (0,1]")
    for camera,_ in cameras:
        camera.validate(allow_yoloe=pipeline.config.allow_yoloe_labels)
        if abs(camera.stamp-pipeline.stamp) > pipeline.config.max_camera_time_delta:
            raise ValueError("Camera annotation is not synchronized with the latest cloud")
    # Check all labels before clearing any retained state.
    names = set(pipeline.labels.values())
    names.update(d.label for camera,_ in cameras for d in camera.detections
                 if d.score >= pipeline.config.min_camera_score)
    if len(names) > pipeline.config.max_labels:
        raise ValueError("label vocabulary is full")
    # Precompute all camera geometry before mutating retained map state. Each
    # scan uploads the world points/map-validity once; mask policy still runs
    # independently per camera with the same compact projection contract.
    projected = pipeline._cuda_projections([camera for camera,_ in cameras])
    kernels = native.annotation_kernels if pipeline.config.native_kernels and native.kernels is not None else None
    # The operational four-camera sum is sequential float32 in both paths.
    # Larger NumPy reductions can use a different summation tree.
    if (native.sparse_dense_evidence and len(cameras) <= 4 and hasattr(kernels, "fuse_camera_evidence")):
        return _fuse_compact(pipeline, cameras, projected, kernels, preserve_previous, return_evidence)
    if (preserve_previous and not return_evidence and pipeline.config.native_kernels
            and native.kernels is not None and native.sparse_dense_evidence):
        return _annotate_sparse_batch(pipeline, cameras, projected)
    previous = (pipeline.semantic.copy(), pipeline.confidence.copy(), pipeline.label_stamp.copy()) \
        if preserve_previous else None
    evidence = []
    stamps = []
    for i,(camera,weight) in enumerate(cameras):
        if not 0 < weight <= 1:
            raise ValueError("Camera reliability must be in (0,1]")
        pipeline.semantic.fill(0)
        pipeline.confidence.fill(0)
        pipeline.label_stamp.fill(-np.inf)
        pipeline.annotate(camera,return_result=False,record_projection=True,
                          _projection=projected[i] if projected is not None else None)
        evidence.append(CameraEvidence(pipeline.semantic.copy(),pipeline.confidence.copy(),
                                       pipeline._visible.copy(),camera.stamp,pipeline.pixel_projection))
        stamps.append(pipeline.label_stamp.copy())
    ids = np.stack([e.semantic for e in evidence])
    confidence = np.stack([e.confidence for e in evidence])
    reliability = np.asarray([weight for _,weight in cameras],np.float32)[:,None]
    weights = confidence*reliability
    chosen,_,sources = vote_labels(ids, weights, use_native=pipeline.config.native_kernels)
    agrees = (ids == chosen) & (ids > 0) & (weights > 0)
    # Keep the commit's lifetime-pinned evidence buffers authoritative.
    # Rebinding one of these arrays would detach the Python adapter from
    # its native map owner and lose history on the next voxel transaction.
    pipeline.semantic[:] = chosen
    np.max(np.where(agrees,confidence,0.),axis=0,out=pipeline.confidence)
    np.max(np.where(agrees,np.stack(stamps),-np.inf),axis=0,out=pipeline.label_stamp)
    if previous is not None:
        old_semantic,old_confidence,old_stamp = previous
        keep = (chosen == 0) | (pipeline.label_stamp < old_stamp)
        pipeline.semantic[keep] = old_semantic[keep]
        pipeline.confidence[keep] = old_confidence[keep]
        pipeline.label_stamp[keep] = old_stamp[keep]
        sources[keep] = 0
    pipeline._visible = np.logical_or.reduce([e.visible for e in evidence])
    pipeline._last_camera = max(e.stamp for e in evidence)
    return (evidence if return_evidence else []),sources


def pixel_visible(projection, width, height, near=.1, tolerance=.1):
    """Simple depth-buffer projection from shared pre-splat camera geometry.

    No SuperMap-specific footprint or label evidence influences the other
    segmentation paths. The common calibrated projection is calculated once.
    """
    indices,v,u,depth,nearest = projection
    front = depth > near
    if not front.all():
        indices,v,u,depth = indices[front],v[front],u[front],depth[front]
        pixels = v*width+u
        buffer = np.full(width*height,np.inf)
        np.minimum.at(buffer,pixels,depth)
        nearest = buffer[pixels]
    keep = depth <= nearest+tolerance
    return indices[keep],v[keep],u[keep]
