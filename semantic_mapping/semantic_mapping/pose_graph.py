"""Backend-independent keyframe correction field and capture provenance.

A correction is T_map_odom, not a body pose. Interpolate within a single
odometry epoch only, matching DELIRIOM's linear translation / SO(3) rule.
A semantic capture stores the correction actually applied to its geometry.
Successive graph revisions therefore apply new @ inverse(applied), never a
global last-keyframe correction and never the same correction twice.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from semantic_mapping import native
from semantic_mapping.dense_cloud import rigid_transform
from semantic_mapping.geometry_utils import invert_se3, transform_points
from semantic_mapping.dense_cloud_io import _transform_msg_to_se3


def stamp_seconds(stamp):
    return int(stamp.sec) + int(stamp.nanosec) * 1e-9


def explicit_transform(msg):
    if native.pose_kernels is not None:
        return native.pose_kernels.explicit_transform(msg)
    q = np.array([msg.rotation.x, msg.rotation.y, msg.rotation.z, msg.rotation.w])
    p = np.array([msg.translation.x, msg.translation.y, msg.translation.z])
    if not np.isfinite(q).all() or not np.isfinite(p).all() or abs(np.linalg.norm(q) - 1.) > 1e-3:
        raise ValueError("pose graph requires a finite unit quaternion")
    return rigid_transform(_transform_msg_to_se3(msg))


class CorrectionField:
    """Immutable checked correction revision for a single map and its odometry sessions."""

    def __init__(self, revision, world_frame, odometry_frame, sessions, keyframes, graph_id=""):
        if revision < 1 or not world_frame or not odometry_frame or world_frame == odometry_frame:
            raise ValueError("invalid correction revision or frame")
        self.revision = int(revision)
        self.graph_id = str(graph_id)
        self.world_frame = world_frame
        self.odometry_frame = odometry_frame
        self.starts = sorted((float(t), int(s)) for s, t in sessions.items())
        if (not self.starts or not np.isfinite([t for t, _ in self.starts]).all()
                or any(a[0] >= b[0] for a, b in zip(self.starts, self.starts[1:]))):
            raise ValueError("session starts must be strictly increasing")
        self.start_times = np.array([t for t, _ in self.starts])
        self.session_ids = [s for _, s in self.starts]
        self.keyframes = {}
        self._slerps = {}
        known = dict(sessions)
        groups = {}
        for session, stamp, pose in keyframes:
            if session not in known or not self.session_for(float(stamp)) == session:
                raise ValueError("keyframe outside its odometry session")
            groups.setdefault(session, []).append((float(stamp), rigid_transform(np.asarray(pose)).copy()))
        for session, entries in groups.items():
            entries.sort(key=lambda pair: pair[0])
            times = np.array([t for t, _ in entries])
            if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                raise ValueError("keyframe times must be strictly increasing per session")
            poses = np.array([p for _, p in entries])
            self.keyframes[session] = (times, poses)

    @classmethod
    def from_msg(cls, msg):
        if len(msg.sessions) != len(msg.session_starts) or len(set(msg.sessions)) != len(msg.sessions):
            raise ValueError("invalid session table")
        if len(msg.keyframes) > 100_000:
            raise ValueError("pose graph keyframe capacity exceeded")
        sessions = {int(s): stamp_seconds(t) for s, t in zip(msg.sessions, msg.session_starts)}
        if native.pose_kernels is not None:
            field = cls(msg.revision, msg.header.frame_id, msg.odometry_frame, sessions, (),
                        graph_id=msg.graph_id)
            field.keyframes = native.pose_kernels.decode_corrections(field.starts, msg.keyframes)
            return field
        return cls(msg.revision, msg.header.frame_id, msg.odometry_frame, sessions,
                   [(int(k.session), stamp_seconds(k.stamp), explicit_transform(k.map_from_odometry))
                    for k in msg.keyframes], graph_id=msg.graph_id)

    def session_for(self, stamp):
        i = bisect_right(self.start_times, float(stamp)) - 1
        return self.session_ids[i] if i >= 0 else None

    def at_many(self, stamps, session):
        stamps = np.asarray(stamps, dtype=np.float64)
        if session not in self.keyframes:
            return None
        times, poses = self.keyframes[session]
        clipped = np.clip(stamps, times[0], times[-1])
        if len(times) == 1:
            return np.repeat(poses[:1], len(stamps), axis=0)
        if session not in self._slerps:
            # Build SciPy's SO(3) interpolator only for queried epochs.
            # Subtract the epoch origin for numeric conditioning.
            self._slerps[session] = Slerp(times - times[0], Rotation.from_matrix(poses[:, :3, :3]))
        b = np.clip(np.searchsorted(times, clipped, side="right"), 1, len(times) - 1)
        a = b - 1
        u = (clipped - times[a]) / (times[b] - times[a])
        result = np.broadcast_to(np.eye(4), (len(stamps), 4, 4)).copy()
        result[:, :3, :3] = self._slerps[session](clipped - times[0]).as_matrix()
        result[:, :3, 3] = (1. - u[:, None]) * poses[a, :3, 3] + u[:, None] * poses[b, :3, 3]
        return result

    def at(self, stamp, session=None):
        if session is None:
            session = self.session_for(stamp)
        if session is None or self.session_for(stamp) != session:
            return None
        poses = self.at_many([stamp], session)
        return None if poses is None else poses[0]


@dataclass(frozen=True)
class Capture:
    stamp: float
    session: int
    applied: np.ndarray


class CaptureRegistry:
    """Bounded capture provenance; unanchored legacy geometry has capture -1."""

    def __init__(self, max_captures=100_000):
        self.captures: dict[int, Capture] = {}
        self.next_id = 0
        self.max_captures = max_captures

    def copy(self):
        """Stage registrations and pruning independently, sharing immutable captures."""
        registry = CaptureRegistry(self.max_captures)
        registry.next_id = self.next_id
        registry.captures = self.captures.copy()
        return registry

    def to_record(self, field, used_ids):
        """Snapshot applied transforms, bound to one explicitly identified graph."""
        if not field.graph_id:
            raise ValueError("pose provenance requires an explicit graph identity")
        used = {int(i) for i in used_ids if i >= 0}
        if not used <= self.captures.keys():
            raise ValueError("missing capture provenance")
        return {"graph_id": field.graph_id, "world_frame": field.world_frame,
                "odometry_frame": field.odometry_frame, "revision": field.revision, "next_id": self.next_id,
                "captures": [{"id": i, "stamp": self.captures[i].stamp,
                              "session": self.captures[i].session,
                              "applied": self.captures[i].applied.ravel().tolist()}
                             for i in sorted(used)]}

    @staticmethod
    def matches_graph(record, field):
        return (bool(field.graph_id) and record["graph_id"] == field.graph_id
                and record["world_frame"] == field.world_frame
                and record["odometry_frame"] == field.odometry_frame)

    @classmethod
    def from_record(cls, record, max_captures=100_000):
        """Validate a saved registry before making any of its anchors live."""
        registry = cls(max_captures)
        if not all(isinstance(record.get(k), str) and record[k]
                   for k in ("graph_id", "world_frame", "odometry_frame")):
            raise ValueError("invalid saved pose graph identity")
        if record["world_frame"] == record["odometry_frame"]:
            raise ValueError("invalid saved pose graph frames")
        registry.next_id = int(record["next_id"])
        if int(record["revision"]) < 1 or registry.next_id < 0 or len(record["captures"]) > max_captures:
            raise ValueError("invalid saved capture capacity")
        for row in record["captures"]:
            ident, stamp, session = int(row["id"]), float(row["stamp"]), int(row["session"])
            if (ident < 0 or ident >= registry.next_id or ident in registry.captures
                    or not np.isfinite(stamp) or session < 0):
                raise ValueError("invalid saved capture")
            applied = rigid_transform(np.asarray(row["applied"], dtype=np.float64).reshape(4, 4))
            registry.captures[ident] = Capture(stamp, session, applied.copy())
        return registry

    def register(self, stamp, session, applied):
        if len(self.captures) >= self.max_captures:
            raise ValueError("capture provenance capacity exceeded")
        ident = self.next_id
        self.next_id += 1
        self.captures[ident] = Capture(float(stamp), int(session), rigid_transform(applied).copy())
        return ident

    def unplaced(self, field, used_ids):
        """Captures that cannot keep their original odometry session in this revision."""
        invalid = set()
        for ident in used_ids:
            if ident < 0:
                continue
            capture = self.captures.get(ident)
            if (capture is None or capture.session not in field.keyframes
                    or field.session_for(capture.stamp) != capture.session):
                invalid.add(ident)
        return invalid

    def plan(self, field, used_ids, *, translation_tol=1e-5, rotation_tol=1e-6):
        """Return deltas and proposed replacements; commit only after geometry moves."""
        delta, replacement = {}, {}
        groups = {}
        for ident in set(int(i) for i in used_ids if i >= 0):
            capture = self.captures.get(ident)
            if capture is not None and field.session_for(capture.stamp) == capture.session:
                groups.setdefault(capture.session, []).append((ident, capture))
        for session, captures in groups.items():
            now = field.at_many([c.stamp for _, c in captures], session)
            if now is None:
                continue
            old = np.array([c.applied for _, c in captures])
            rotation = now[:, :3, :3] @ old[:, :3, :3].transpose(0, 2, 1)
            translation = now[:, :3, 3] - np.einsum("nij,nj->ni", rotation, old[:, :3, 3])
            if translation_tol == 0 and rotation_tol == 0:
                # Exact placement compares the stored poses directly. Forming
                # R @ R.T can introduce roundoff for an unchanged rotation,
                # and squaring a tiny displacement can underflow to zero.
                changed = np.any(now != old, axis=(1, 2))
            else:
                changed = ((np.linalg.norm(translation, axis=1) > translation_tol)
                           | (np.linalg.norm(rotation - np.eye(3), axis=(1, 2)) > rotation_tol))
            for i in np.flatnonzero(changed):
                ident, capture = captures[i]
                change = np.eye(4)
                change[:3, :3], change[:3, 3] = rotation[i], translation[i]
                delta[ident] = change
                replacement[ident] = Capture(capture.stamp, capture.session, now[i])
        return delta, replacement

    def commit(self, replacement, used_ids):
        self.captures.update(replacement)
        used = set(int(i) for i in used_ids if i >= 0)
        self.captures = {i: c for i, c in self.captures.items() if i in used}


def apply_point_deltas(points, capture_ids, deltas, *, use_native=True):
    """Transform just the groups whose originating capture changed."""
    if not len(points) or len(capture_ids) != len(points) or not deltas:
        return points, False
    ids = np.asarray(capture_ids, dtype=np.int64)
    if (use_native and hasattr(native.pose_kernels, "transform_captures") and isinstance(deltas, dict)
            and isinstance(points, np.ndarray) and points.dtype == np.float64):
        mode = native.dot_mode()
        if mode is not None:
            changed = native.pose_kernels.transform_captures(points, ids, deltas, mode)
            if changed is None:
                return points, False
            result, singletons = changed
            for i in singletons:
                result[i] = transform_points(deltas[int(ids[i])], points[i])[0]
            return result, True
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_ids)) + 1, len(ids)]
    result = None
    for first, last in zip(starts, starts[1:]):
        delta = deltas.get(int(sorted_ids[first]))
        if delta is None:
            continue
        if result is None:
            result = np.array(points, copy=True)
        ix = order[first:last]
        result[ix] = transform_points(delta, points[ix])
    return (points, False) if result is None else (result, True)


class CaptureNotPlaced(ValueError):
    """Temporary lack of a trustworthy placement; not malformed sensor data."""


def validate_scan_quality(observation):
    """A timed, consistent producer-qualified capture may enter persistent fusion.

    Legacy observations without the optional quality metadata retain their
    existing contract. The motion bound is a displacement, not pose error.
    """
    if observation.has_scan_quality and (
            not observation.registration_consistent
            or not np.isfinite(observation.sensor_motion_bound)
            or observation.sensor_motion_bound < 0):
        raise CaptureNotPlaced("scan registration or acquisition timing is untrusted")


def validate_capture_session(observation, field, cloud_session, camera_stamps):
    """The graph revision must know the producer's actual odometry epoch."""
    if not observation.has_scan_quality or field is None:
        return
    if (cloud_session != observation.odometry_session
            or any(field.session_for(t) != cloud_session for t in camera_stamps)):
        raise CaptureNotPlaced("capture crosses or awaits its declared odometry session")


def matched_transform(field, stamp, odometry_frame, world_from_odometry):
    """Delta from the bundle's original explicit pose to the latest revision."""
    if field is None:
        raise CaptureNotPlaced("waiting for a matching pose-graph correction field")
    if odometry_frame != field.odometry_frame:
        raise ValueError("observation odometry frame differs from pose graph")
    # The cloud header and scan-end posterior can straddle a restart. Skip
    # that tiny interval, rather than assigning geometry to the wrong epoch.
    if len(field.start_times) > 1 and np.min(np.abs(field.start_times[1:] - stamp)) <= .2:
        raise CaptureNotPlaced("capture is too close to an odometry restart")
    session = field.session_for(stamp)
    current = field.at(stamp, session)
    if current is None:
        raise CaptureNotPlaced("capture is not yet placed in the SLAM graph")
    return session, current, current @ invert_se3(world_from_odometry)
