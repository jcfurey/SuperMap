"""Ordered frame views and per-camera tracklet reconciliation.

The public object dictionary stays authoritative across map restoration,
point replacement and lifecycle changes. A frame index only holds references
to the tracklets in use, never an independent copy of the Kalman state.
"""
from __future__ import annotations

import numpy as np

from semantic_mapping import native
from semantic_mapping.types import ObjectStatus

TRACK_MAX_AGE = 3.


def camera_view(objects, tracks, stream, stamp, project):
    """Partition in insertion order. A stale 2D track still records camera ownership."""
    if native.registry_kernels is not None:
        return native.registry_kernels.camera_view(
            objects, tracks, stream, stamp, TRACK_MAX_AGE, project, ObjectStatus.DISAPPEARED)
    live, retired, local, foreign, localized = [], set(), [], [], []
    for obj in objects.values():
        if obj.status == ObjectStatus.DISAPPEARED:
            retired.add(obj.instance_id)
            continue
        live.append(obj)
        has_points = len(obj.points_world) != 0
        localized.append(has_points)
        entry = tracks.get((obj.instance_id, stream)) if stream else (obj.track, obj.latest_stamp)
        foreign.append(entry is None and not has_points)
        local.append(entry if not stream or (entry is not None and stamp - entry[1] <= TRACK_MAX_AGE) else None)
    boxes = (np.array([o.bbox3d for o in live], dtype=np.float64).reshape(-1, 6)
             if project else np.empty((0, 6)))
    return live, retired, local, np.asarray(foreign, bool), np.asarray(localized, bool), boxes


def _survivor(instance_id, changes):
    for _ in range(len(changes) + 1):
        target = changes.get(instance_id, instance_id)
        if target == instance_id:
            return instance_id
        instance_id = target
    raise ValueError("cyclic instance remap")


def surviving_ids(ids, changes):
    if not changes:
        return ids
    if native.registry_kernels is not None:
        return native.registry_kernels.surviving_ids(ids, changes)
    return [_survivor(i, changes) for i in ids]


def reconcile_tracks(objects, previous, hints, merged, reconciled, ids, detections, stream, stamp):
    """Rekey tracks in two stages, then refresh the current camera's entries."""
    if native.registry_kernels is not None:
        return native.registry_kernels.reconcile_tracks(
            objects, previous, hints, merged, reconciled, ids, [d.track_id for d in detections],
            stream, stamp, TRACK_MAX_AGE, ObjectStatus.DISAPPEARED)

    def resolve(key):
        if merged:
            key = _survivor(key, merged)
        return _survivor(key, reconciled) if reconciled else key

    tracks = {}
    for (instance_id, camera), entry in previous.items():
        instance_id = resolve(instance_id)
        obj = objects.get(instance_id)
        key = (instance_id, camera)
        if obj is not None and obj.status != ObjectStatus.DISAPPEARED:
            if key not in tracks or tracks[key][1] < entry[1]:
                tracks[key] = entry
    for instance_id in ids:
        obj = objects.get(instance_id)
        if obj is not None and obj.status != ObjectStatus.DISAPPEARED:
            tracks[(instance_id, stream)] = (obj.track, stamp)
    sources = {}
    for key, (instance_id, seen) in hints.items():
        if stamp - seen > TRACK_MAX_AGE:
            continue
        instance_id = resolve(instance_id)
        if (instance_id, key[0]) in tracks:
            sources[key] = (instance_id, seen)
    for detection, instance_id in zip(detections, ids):
        if detection.track_id is not None and (instance_id, stream) in tracks:
            sources[(stream, detection.track_id)] = (instance_id, stamp)
    return tracks, sources
