"""Visibility-tested multi-camera voting for one authoritative LiDAR scan."""
from dataclasses import dataclass
import numpy as np


def vote_labels(labels, weights, unknown=0):
    """Weighted agreement over independent camera observations (K,N arrays).

    Unknown observations never vote. Ties are deterministic in camera order;
    the returned bitset identifies every agreeing source camera.
    """
    labels = np.asarray(labels)
    weights = np.asarray(weights, dtype=np.float32)
    if labels.ndim != 2 or weights.shape != labels.shape:
        raise ValueError("Expected matching camera-by-point label and weight arrays")
    k,n = labels.shape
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


def annotate_cameras(pipeline, cameras):
    """Fuse multiple calibrated camera annotations on an already built surface graph.

    Each camera is independently projected by DenseCloudPipeline.annotate,
    including depth and foreground occlusion checks. Vote in voxel space
    rather than letting the last camera silently overwrite all previous ones.
    cameras: sequence of (CameraLabels, reliability weight).
    """
    evidence = []
    stamps = []
    for camera,weight in cameras:
        if not 0 < weight <= 1:
            raise ValueError("Camera reliability must be in (0,1]")
        pipeline.semantic.fill(0)
        pipeline.confidence.fill(0)
        pipeline.label_stamp.fill(-np.inf)
        pipeline.annotate(camera,return_result=False,record_projection=True)
        evidence.append(CameraEvidence(pipeline.semantic.copy(),pipeline.confidence.copy(),
                                       pipeline._visible.copy(),camera.stamp,pipeline.pixel_projection))
        stamps.append(pipeline.label_stamp.copy())
    if not evidence:
        return evidence,np.zeros(len(pipeline.cells),np.uint32)
    ids = np.stack([e.semantic for e in evidence])
    confidence = np.stack([e.confidence for e in evidence])
    reliability = np.asarray([weight for _,weight in cameras],np.float32)[:,None]
    chosen,_,sources = vote_labels(ids,confidence*reliability)
    agrees = (ids==chosen) & (ids>0)
    pipeline.semantic = chosen
    pipeline.confidence = np.max(np.where(agrees,confidence,0.),axis=0)
    pipeline.label_stamp = np.max(np.where(agrees,np.stack(stamps),-np.inf),axis=0)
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
