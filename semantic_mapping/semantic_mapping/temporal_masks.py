"""Bounded, motion-aware temporal evidence for streaming camera masks.

The detector remains the source of semantic observations. A low-confidence
candidate can continue an established track, but cannot create one. A briefly
missing mask is warped by backward optical flow and retained only where the
current image agrees with the previous one. This is not persistent mapping.
"""
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np

from semantic_mapping.types import Detection2D


@dataclass(frozen=True)
class TemporalMaskConfig:
    enter_score: float = .25
    retain_score: float = .15
    scene_enter_score: float = .20
    max_hold_s: float = .20
    match_iou: float = .18
    flow_width: int = 240
    max_photometric_error: float = 25.
    min_motion_support: float = .65
    scene_labels: tuple = ("terrain", "vegetation", "sky")
    resolve_overlaps: bool = True

    def __post_init__(self):
        if not 0 <= self.retain_score <= self.enter_score <= 1:
            raise ValueError("invalid temporal mask confidence thresholds")
        if not self.retain_score <= self.scene_enter_score <= 1:
            raise ValueError("invalid scene threshold")
        if not 0 <= self.max_hold_s <= 2 or self.flow_width < 64:
            raise ValueError("invalid temporal mask hold duration or flow resolution")
        if not 0 <= self.match_iou <= 1 or not 0 <= self.min_motion_support <= 1:
            raise ValueError("invalid temporal mask association thresholds")


@dataclass
class _Track:
    ident: int
    detection: Detection2D
    small: np.ndarray
    observed_stamp: float
    observed_score: float


def _iou(a, b):
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 0.


def _bbox(mask, width, height):
    # Called on the small warp grid: O(flow_width*height) rather than full RGB.
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    h, w = mask.shape
    return np.array([xs.min()*width/w, ys.min()*height/h,
                     (xs.max()+1)*width/w, (ys.max()+1)*height/h], np.float64)


def _box_iou(a, b):
    overlap = np.maximum(0., np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    inter = np.prod(overlap)
    union = np.prod(np.maximum(0., a[2:]-a[:2])) + np.prod(np.maximum(0., b[2:]-b[:2])) - inter
    return float(inter / union) if union > 0 else 0.


def resolve_mask_overlaps(detections, scene_labels):
    """Explicitly resolve competing broad scene/object masks before voxel fusion.

    Instance masks take priority over broad scene regions. Within either group,
    current observations outrank coasting masks, then confidence wins. Different
    classes do not claim the same pixel. The default raw cloud annotator's
    conservative overlap behavior is unchanged for callers not using this.
    """
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: (d.label not in scene_labels,
                                               d.observed, d.score), reverse=True)
    occupied = np.zeros(ordered[0].mask.shape, bool)
    accepted = []
    for d in ordered:
        mask = d.mask & ~occupied
        if mask.any():
            accepted.append(replace(d, mask=mask))
            occupied |= mask
    return accepted


class TemporalMaskStabilizer:
    """One instance per ordered camera stream; call in capture-time order."""
    def __init__(self, config=None):
        self.config = config or TemporalMaskConfig()
        self.reset()

    def reset(self):
        self._previous = None
        self._stamp = None
        self._tracks = []
        # Retire all old tracks at a cut without recycling their source IDs.
        self._next_id = getattr(self, "_next_id", 1)
        self.stats = {"observed": 0, "held": 0, "rejected": 0}

    def prepare(self, image, detections):
        """Independent per-frame decoding/resampling, safe to run in parallel."""
        h,w = image.shape[:2]
        width = min(w,self.config.flow_width)
        height = max(1,round(h*width/w))
        small_image = cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small_image,cv2.COLOR_BGR2GRAY) if small_image.ndim == 3 else small_image
        candidates = [d for d in detections if d.mask is not None and d.score >= self.config.retain_score]
        for d in candidates:
            d.validate_mask((h,w))
        masks = [cv2.resize(d.mask.astype(np.uint8),(width,height),
                            interpolation=cv2.INTER_NEAREST).astype(bool) for d in candidates]
        return (h,w,gray,candidates,masks)

    def update(self,image,stamp,detections):
        output = self.update_prepared(stamp,self.prepare(image,detections))
        return self.resolve(output)

    def resolve(self,detections):
        return resolve_mask_overlaps(detections,self.config.scene_labels) if self.config.resolve_overlaps else detections

    def update_prepared(self, stamp, prepared):
        """Only association and motion evidence are serialized in capture order."""
        if not math.isfinite(stamp):
            raise ValueError("capture stamp must be finite")
        h,w,gray,candidates,masks = prepared
        height,width = gray.shape
        if self._stamp is not None and (stamp <= self._stamp or stamp-self._stamp > .5
                or self._previous.shape != gray.shape):
            self.reset()
        cfg = self.config
        warped = []
        motion_ok = None
        if self._tracks and self._previous is not None:
            # Backward flow maps current pixels into the previous observation.
            flow = cv2.calcOpticalFlowFarneback(gray, self._previous, None, .5, 3, 15, 2, 5, 1.1, 0)
            yy, xx = np.indices(gray.shape, dtype=np.float32)
            mx, my = xx+flow[..., 0], yy+flow[..., 1]
            prior_gray = cv2.remap(self._previous, mx, my, cv2.INTER_LINEAR)
            residual = cv2.absdiff(gray, prior_gray)
            motion_ok = ((residual <= cfg.max_photometric_error) & (mx >= 0) & (mx < width-1)
                         & (my >= 0) & (my < height-1))
            for tr in self._tracks:
                warped.append(cv2.remap(tr.small, mx, my, cv2.INTER_NEAREST).astype(bool))
        # Greedy same-label association on warped masks. Very small instances
        # may vanish at the flow resolution; their actual box can still match.
        pairs = []
        for i, tr in enumerate(self._tracks):
            predicted = warped[i] if warped else tr.small.astype(bool)
            pred_box = _bbox(predicted, w, h)
            if pred_box is None:
                pred_box = tr.detection.bbox
            for j, d in enumerate(candidates):
                if d.label != tr.detection.label:
                    continue
                overlap = max(_iou(predicted, masks[j]), .65*_box_iou(pred_box, d.bbox))
                if overlap >= cfg.match_iou:
                    pairs.append((overlap, i, j))
        used_tracks, used_detections, tracks, output = set(), set(), [], []
        for _, i, j in sorted(pairs, reverse=True):
            if i in used_tracks or j in used_detections:
                continue
            tr, d = self._tracks[i], candidates[j]
            observed = replace(d, track_id=tr.ident, observed=True, temporal_age=0.)
            tracks.append(_Track(tr.ident, observed, masks[j].astype(np.uint8), stamp, d.score))
            output.append(observed)
            used_tracks.add(i); used_detections.add(j)
        for j, d in enumerate(candidates):
            if j in used_detections:
                continue
            threshold = cfg.scene_enter_score if d.label in cfg.scene_labels else cfg.enter_score
            if d.score < threshold:
                continue
            ident = self._next_id
            self._next_id += 1
            observed = replace(d, track_id=ident, observed=True, temporal_age=0.)
            tracks.append(_Track(ident, observed, masks[j].astype(np.uint8), stamp, d.score))
            output.append(observed)
        observed_count = len(output)
        observed_tracks = list(tracks)
        # Coast only a short time and only on motion-supported image pixels.
        for i, tr in enumerate(self._tracks):
            age = stamp-tr.observed_stamp
            if i in used_tracks or age > cfg.max_hold_s or motion_ok is None:
                continue
            pred = warped[i]
            area = np.count_nonzero(pred)
            if area < 4 or np.count_nonzero(pred & motion_ok)/area < cfg.min_motion_support:
                continue
            # If a new, contradictory instance covers most of this mask, do
            # not resurrect the old instance even if image motion is small.
            if any(other.detection.label != tr.detection.label and
                   _iou(pred,other.small.astype(bool)) > .6 for other in observed_tracks):
                continue
            pred &= motion_ok
            box = _bbox(pred, w, h)
            if box is None:
                continue
            full = cv2.resize(pred.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            score = tr.observed_score * (1.-.45*age/max(cfg.max_hold_s, 1e-6))
            held = replace(tr.detection, bbox=box, mask=full, score=float(score),
                           observed=False, temporal_age=float(age))
            tracks.append(_Track(tr.ident, held, pred.astype(np.uint8), tr.observed_stamp, tr.observed_score))
            output.append(held)
        self._previous, self._stamp, self._tracks = gray, float(stamp), tracks
        self.stats = {"observed": observed_count, "held": len(output)-observed_count,
                      "rejected": len(candidates)-observed_count}
        return output
