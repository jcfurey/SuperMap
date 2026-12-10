"""Visibility-tested multi-camera voting for one authoritative LiDAR scan."""
from dataclasses import dataclass
import numpy as np

from semantic_mapping import native


def vote_labels(labels, weights, unknown=0, *, use_native=True):
    """Weighted agreement over independent camera observations (K,N arrays).

    Unknown observations never vote. Ties are deterministic in camera order;
    the returned bitset identifies every agreeing source camera.
    """
    labels = np.asarray(labels)
    weights = np.asarray(weights, dtype=np.float32)
    if labels.ndim != 2 or weights.shape != labels.shape:
        raise ValueError("Expected matching camera-by-point label and weight arrays")
    k,n = labels.shape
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
    for i in range(k):
        valid = (labels[i]!=unknown) & (weights[i]>0)
        agree = (labels==labels[i]) & (weights>0)
        score = np.sum(np.where(agree,weights,0.),axis=0)
        change = valid & (score>best)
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


def annotate_cameras(pipeline, cameras, *, preserve_previous=False):
    """Fuse multiple calibrated camera annotations on an already built surface graph.

    Each camera is independently projected by DenseCloudPipeline.annotate,
    including depth and foreground occlusion checks. Vote in voxel space
    rather than letting the last camera silently overwrite all previous ones.
    cameras: sequence of (CameraLabels, reliability weight).
    preserve_previous: retain unseen or more recent world-voxel evidence
    from prior snapshots/scans; use for persistent mapping, not fresh scans.
    """
    cameras = list(cameras)
    if not cameras:
        return [], np.zeros(len(pipeline.cells),np.uint32)
    if len(cameras)>32 or any(not np.isfinite(w) or not 0 < w <= 1 for _,w in cameras):
        raise ValueError("Expected at most 32 cameras with reliability in (0,1]")
    for camera,_ in cameras:
        camera.validate(allow_yoloe=pipeline.config.allow_yoloe_labels)
        if abs(camera.stamp-pipeline.stamp)>pipeline.config.max_camera_time_delta:
            raise ValueError("Camera annotation is not synchronized with the latest cloud")
    previous = (pipeline.semantic.copy(), pipeline.confidence.copy(), pipeline.label_stamp.copy()) \
        if preserve_previous else None
    # Check all labels before clearing any retained state.
    names = set(pipeline.labels.values())
    names.update(d.label for camera,_ in cameras for d in camera.detections
                 if d.score>=pipeline.config.min_camera_score)
    if len(names)>pipeline.config.max_labels:
        raise ValueError("label vocabulary is full")
    # Precompute all camera geometry before mutating retained map state. Each
    # scan uploads the world points/map-validity once; mask policy still runs
    # independently per camera with the same compact projection contract.
    projected = pipeline._cuda_projections([camera for camera,_ in cameras])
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
    chosen,_,sources = vote_labels(ids,confidence*reliability,use_native=pipeline.config.native_kernels)
    agrees = (ids==chosen) & (ids>0)
    # Keep the commit's lifetime-pinned evidence buffers authoritative.
    # Rebinding one of these arrays would detach the Python adapter from
    # its native map owner and lose history on the next voxel transaction.
    pipeline.semantic[:] = chosen
    np.max(np.where(agrees,confidence,0.),axis=0,out=pipeline.confidence)
    np.max(np.where(agrees,np.stack(stamps),-np.inf),axis=0,out=pipeline.label_stamp)
    if previous is not None:
        old_semantic,old_confidence,old_stamp=previous
        keep=(chosen==0)|(pipeline.label_stamp<old_stamp)
        pipeline.semantic[keep]=old_semantic[keep]
        pipeline.confidence[keep]=old_confidence[keep]
        pipeline.label_stamp[keep]=old_stamp[keep]
        sources[keep]=0
    pipeline._visible = np.logical_or.reduce([e.visible for e in evidence])
    pipeline._last_camera = max(e.stamp for e in evidence)
    return evidence,sources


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
