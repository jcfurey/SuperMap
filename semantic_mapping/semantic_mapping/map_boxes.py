"""Map-axis object boxes supported by current registered LiDAR returns."""
from dataclasses import dataclass, replace
import numpy as np

from semantic_mapping.geometry_utils import bbox3d_gap, centroid, iou_3d


@dataclass
class MapBox:
    label: str
    confidence: float
    bounds: np.ndarray  # xmin,ymin,zmin,xmax,ymax,zmax in map coordinates
    count: int
    camera_tracks: frozenset
    observed: bool = True
    track_id: int = 0


def compatible(a,b,gate=.65):
    if a.label != b.label:
        return False
    overlap = iou_3d(a.bounds,b.bounds)
    distance = np.linalg.norm(centroid(a.bounds)-centroid(b.bounds))
    gap = bbox3d_gap(a.bounds,b.bounds)
    return overlap > .08 or (distance < gate and gap < .25)


def merge_camera_boxes(proposals):
    """Coalesce overlapping same-class boxes from distinct camera views."""
    output = []
    for box in sorted(proposals,key=lambda x:x.confidence,reverse=True):
        match = next((i for i,prior in enumerate(output)
                    if not ({x[0] for x in prior.camera_tracks} & {x[0] for x in box.camera_tracks}) and compatible(prior,box)),None)
        if match is None:
            output.append(box)
        else:
            prior = output[match]
            bounds = np.r_[np.minimum(prior.bounds[:3],box.bounds[:3]),
                         np.maximum(prior.bounds[3:],box.bounds[3:])]
            output[match] = replace(prior,bounds=bounds,count=prior.count+box.count,
                                  camera_tracks=prior.camera_tracks | box.camera_tracks,
                                  observed=prior.observed or box.observed)
    return output


class MapBoxTracker:
    """Associate current map-frame boxes without retaining unsupported geometry."""
    def __init__(self,alpha=.75):
        self.alpha = alpha
        self.previous = []
        self.stamp = None
        self.next_id = 1

    def update(self,stamp,proposals):
        if self.stamp is not None and (stamp <= self.stamp or stamp-self.stamp > .6):
            self.previous = []
        merged = merge_camera_boxes(proposals)
        pairs = []
        for i,prev in enumerate(self.previous):
            for j,box in enumerate(merged):
                if compatible(prev,box):
                    score = iou_3d(prev.bounds,box.bounds)+.25*bool(prev.camera_tracks & box.camera_tracks)
                    pairs.append((score,i,j))
        used_i = set();used_j = set();out = []
        for _,i,j in sorted(pairs,reverse=True):
            if i in used_i or j in used_j:
                continue
            prev,box = self.previous[i],merged[j]
            # Smooth map-coordinate extents, never the robot's heading.
            bounds = self.alpha*box.bounds+(1-self.alpha)*prev.bounds
            out.append(replace(box,bounds=bounds,track_id=prev.track_id))
            used_i.add(i);used_j.add(j)
        for j,box in enumerate(merged):
            if j in used_j:
                continue
            out.append(replace(box,track_id=self.next_id));self.next_id += 1
        self.previous = out
        self.stamp = stamp
        return out
