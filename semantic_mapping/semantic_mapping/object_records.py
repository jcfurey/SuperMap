"""Lifetime-pinned native point-record generations and compatibility adapters.

The Python ObjectInstance is still the identity/lifecycle owner. Its five
public arrays are stable views of the active C++ allocation(s); unchanged
buffers keep their exact ndarray identity for prepared projection caches.
Legacy callers may replace arrays or edit them in place. A replaced field
invalidates native ownership until a complete aligned generation is staged.
No native operation reads a stale allocation in preference to a public field.
"""
from __future__ import annotations

import numpy as np

from semantic_mapping import native


FIELDS = ("points_world", "point_log_odds", "point_membership", "point_support", "point_capture")


def backend():
    kernels = native.object_record_kernels
    if native.kernels is None or native.object_kernels is None or not hasattr(kernels, "ObjectRecordState"):
        return None
    return kernels.ObjectRecordState


def arrays(instance):
    return tuple(getattr(instance, name) for name in FIELDS)


def current(instance):
    """Return only a state that still owns every public array."""
    state = getattr(instance, "_record_state", None)
    views = getattr(instance, "_record_views", ())
    if state is None or backend() is None:
        return None
    if (len(views) != len(FIELDS)
            or any(getattr(instance, name) is not view for name, view in zip(FIELDS, views))
            or views[0].shape != (state.size, 3)
            or any(view.ndim != 1 for view in views[1:])
            or any(not view.flags.c_contiguous for view in views)
            or any(view.dtype != np.float64 for view in views[:-1])
            or views[-1].dtype != np.int64):
        # Public field replacement is a supported escape hatch; never let a
        # later native update use stale point evidence or an old capture ID.
        instance._record_state = None
        instance._record_views = ()
        return None
    return state


def stage(instance, state):
    """Build all new views before the corresponding commit."""
    old = current(instance) if instance is not None else None
    views = state.arrays(old, instance._record_views) if old is not None else state.arrays()
    return state, views


def commit(instance, staged):
    state, views = staged
    for name, view in zip(FIELDS, views):
        setattr(instance, name, view)
    if state is None:
        instance._record_state = None
        instance._record_views = ()
    else:
        instance._record_state = state
        instance._record_views = views


def adopt(instance):
    """Adopt an already complete legacy generation; preserve unusual inputs."""
    cls = backend()
    if cls is None or current(instance) is not None:
        return
    views = arrays(instance)
    if (any(not isinstance(view, np.ndarray) or view.dtype != np.float64 for view in views[:-1])
            or not isinstance(views[-1], np.ndarray) or views[-1].dtype != np.int64):
        return
    try:
        state = cls.adopt(*views)
    except ValueError:
        return
    commit(instance, stage(None, state))


def spawned(points, capture, track_support):
    cls = backend()
    if cls is None or points.dtype != np.float64:
        return None
    return stage(None, cls.spawn(points, capture, track_support))


def cleared(instance):
    points = np.zeros((0, 3), dtype=np.float64)
    new = spawned(points, -1, False)
    if new is None:
        new = None, (points, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64))
    commit(instance, new)


def copy_geometry(destination, source, *, copy):
    """Copy/transfer the whole aligned geometry, never individual anchors."""
    state = current(source)
    if state is not None:
        staged = stage(None, state.copy()) if copy else (state, source._record_views)
    else:
        staged = None, tuple(a.copy() if copy else a for a in arrays(source))
    commit(destination, staged)
    if staged[0] is None:
        adopt(destination)


def stage_points(instance, points):
    state = current(instance)
    if points is instance.points_world:
        return None
    if state is not None and points.dtype == np.float64 and points.shape == instance.points_world.shape:
        return stage(instance, state.replace_points(points))
    return None, (points, *arrays(instance)[1:])


def clear_captures(instance):
    state = current(instance)
    if state is not None:
        commit(instance, stage(instance, state.clear_captures()))
    else:
        instance.point_capture = np.zeros(0, dtype=np.int64)
        adopt(instance)


def native_storage(objects):
    """Current logical owned bytes and generation count (not process RSS)."""
    count = size = 0
    for obj in objects:
        state = current(obj)
        if state is not None:
            count += 1
            size += state.storage_bytes
    return count, size
