"""Persist and restore the object map M_t across sessions.

A living spatial memory has to outlive the process that built it: a robot
that mapped a building yesterday should start today knowing what it saw,
which instance IDs it assigned, and how each object's state evolved. This
module writes the complete map state -- per-instance points with their
geometric log-odds and membership evidence, label beliefs, lifecycle status,
2D tracklet, timestamps, hit counts, and the temporal-edge trajectory --
plus the ID counter, so a restored map continues exactly where it stopped
and never reuses an ID.

Layout::

    <map_dir>/map.json                  header, ID counter, and every instance's scalar fields
    <map_dir>/map_arrays-<save>.npz     points_<id>, log_odds_<id>, membership_<id> per instance
                                        (+ support_<id> when bbox support is tracked)

Saves are atomic. The arrays go to a file unique to this save, written via
a temporary file, fsync'ed, and renamed into place; ``map.json`` -- which
names that arrays file -- is replaced the same way last, and is the commit
marker. A crash at any point leaves the previous ``map.json`` and the
arrays file it names intact, so the directory always loads as either the
old or the new map. Arrays files no committed header refers to are removed
after the commit. Maps written before this scheme (a fixed
``map_arrays.npz``, no ``arrays_file`` in the header) still load.

Points are stored as float64: float32 has a 24-bit mantissa, which leaves
centimetre-level steps at world coordinates around 1e5 m (e.g. UTM
eastings). Older maps with float32 points load unchanged.

Resuming (the default when loading) treats the restored objects the way the
tracker treats anything that left the field of view: active instances come
back as *occluded* with a reset 2D tracklet, since a tracklet is
camera-relative and meaningless after a restart, while the 3D state, label,
ID, and history carry over. Re-observation then goes through the 3D
re-activation stage (Sec. IV-B), and the geometric-consistency update
retires objects that are gone.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from semantic_mapping.object_map import ObjectMap
from semantic_mapping import persistent_obb
from semantic_mapping.tracking import current_bbox, init_track
from semantic_mapping.types import ObjectInstance, ObjectStatus, TrackKalmanState

MAP_FORMAT_VERSION = 1
MAP_JSON = "map.json"
MAP_ARRAYS = "map_arrays.npz"
"""Arrays file of maps written before atomic saves; see ``arrays_file`` in the header."""
_ARRAYS_PREFIX = "map_arrays"
_GENERATION = rf"{_ARRAYS_PREFIX}-[0-9]{{8}}T[0-9]{{6}}-[0-9a-f]{{8}}\.npz"
_SAVE_FILE = re.compile(rf"{_GENERATION}|\.(?:{_GENERATION}|map\.json)\.[a-z0-9_]{{8}}\.tmp")


def _floats(values) -> list[float]:
    return [float(v) for v in np.asarray(values, dtype=np.float64).ravel()]


def instance_to_record(obj: ObjectInstance, *, include_obb=True) -> dict:
    """Everything about an instance except its per-point arrays, as JSON-safe values."""
    record = {
        "instance_id": int(obj.instance_id),
        "label_belief": {str(k): float(v) for k, v in obj.label_belief.items()},
        "bbox3d": _floats(obj.bbox3d),
        "status": obj.status.value,
        "track": {"state": _floats(obj.track.state), "covariance": _floats(obj.track.covariance)},
        "first_seen_stamp": float(obj.first_seen_stamp),
        "latest_stamp": float(obj.latest_stamp),
        "frames_since_seen": int(obj.frames_since_seen),
        "missed_detection_frames": int(obj.missed_detection_frames),
        "geometry_stamp": obj.geometry_stamp,
        "geometry_hits": int(obj.geometry_hits),
        "geometry_match_stamps": _floats(obj.geometry_match_stamps),
        "is_moving": bool(obj.is_moving),
        "box_capture": int(obj.box_capture),
        "box_corners": _floats(obj.box_corners) if obj.box_corners is not None else None,
        "trajectory_capture": [int(i) for i in obj.trajectory_capture],
        "hits": int(obj.hits),
        "points_contradicted": int(obj.points_contradicted),
        "existence_log_odds": float(obj.existence_log_odds),
        "trajectory": [[float(stamp), _floats(center), str(status)] for stamp, center, status in obj.trajectory],
        "embedding": _floats(obj.embedding) if obj.embedding is not None else None,
        "embedding_count": int(obj.embedding_count),
        "match_stamps": _floats(obj.match_stamps),
        "seen_through_frames": int(obj.seen_through_frames),
    }
    if include_obb and obj.obb_state is not None:
        record["obb_state"] = persistent_obb.state_record(obj.obb_state)
    return record


def instance_from_record(
    record: dict, points: np.ndarray, log_odds: np.ndarray, membership: np.ndarray,
) -> ObjectInstance:
    n = points.shape[0]
    if log_odds.shape[0] != n or membership.shape[0] != n:
        raise ValueError(f"instance {record['instance_id']}: per-point arrays disagree on length")
    track = record["track"]
    return ObjectInstance(
        instance_id=int(record["instance_id"]),
        label_belief={str(k): float(v) for k, v in record["label_belief"].items()},
        points_world=np.asarray(points, dtype=np.float64).reshape(-1, 3),
        point_log_odds=np.asarray(log_odds, dtype=np.float64),
        bbox3d=np.asarray(record["bbox3d"], dtype=np.float64),
        status=ObjectStatus(record["status"]),
        track=TrackKalmanState(
            state=np.asarray(track["state"], dtype=np.float64),
            covariance=np.asarray(track["covariance"], dtype=np.float64).reshape(6, 6),
        ),
        first_seen_stamp=float(record["first_seen_stamp"]),
        latest_stamp=float(record["latest_stamp"]),
        frames_since_seen=int(record["frames_since_seen"]),
        missed_detection_frames=int(record.get("missed_detection_frames", 0)),
        geometry_stamp=record.get("geometry_stamp", float(record['latest_stamp']) if n else None),
        geometry_hits=int(record.get("geometry_hits", 1 if n else 0)),
        geometry_match_stamps=[float(s) for s in record.get("geometry_match_stamps", [])],
        is_moving=bool(record.get("is_moving", False)),
        box_capture=int(record.get("box_capture", -1)),
        box_corners=(np.asarray(record["box_corners"], dtype=np.float64).reshape(8, 3)
                     if record.get("box_corners") is not None else None),
        trajectory_capture=[int(i) for i in record.get("trajectory_capture", [])],
        hits=int(record["hits"]),
        points_contradicted=int(record.get("points_contradicted", 0)),
        existence_log_odds=float(record.get("existence_log_odds", 0.0)),
        point_membership=np.asarray(membership, dtype=np.float64),
        trajectory=[(float(s), np.asarray(c, dtype=np.float64), str(st)) for s, c, st in record.get("trajectory", [])],
        embedding=(np.asarray(record["embedding"], dtype=np.float32) if record.get("embedding") is not None else None),
        embedding_count=int(record.get("embedding_count", 0)),
        match_stamps=[float(s) for s in record.get("match_stamps", [])],
        seen_through_frames=int(record.get("seen_through_frames", 0)),
        obb_state=persistent_obb.state_from_record(record["obb_state"]) if "obb_state" in record else None,
    )


def prepare_for_resume(obj: ObjectInstance) -> None:
    """Make a restored instance safe to track from a fresh, unrelated viewpoint."""
    obj.track = init_track(current_bbox(obj.track))
    obj.obb_state = persistent_obb.historical(obj.obb_state,"restored_requires_measurement")
    if obj.status == ObjectStatus.ACTIVE:
        obj.status = ObjectStatus.OCCLUDED


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:  # e.g. platforms that cannot open directories
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write(path: Path, write) -> None:
    """Write ``path`` via a same-directory temporary file, fsync, and os.replace."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_map(object_map: ObjectMap, path: str | Path, metadata: dict | None = None) -> Path:
    """Write the map to ``path`` (a directory, created if needed). Returns the directory.

    Atomic: see the module docstring.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    records = []
    for obj in sorted(object_map.objects.values(), key=lambda o: o.instance_id):
        records.append(instance_to_record(obj))
        arrays[f"points_{obj.instance_id}"] = np.asarray(obj.points_world, dtype=np.float64).reshape(-1, 3)
        arrays[f"log_odds_{obj.instance_id}"] = np.asarray(obj.point_log_odds, dtype=np.float32)
        arrays[f"membership_{obj.instance_id}"] = np.asarray(obj.point_membership, dtype=np.float32)
        if len(obj.point_capture):
            if len(obj.point_capture) != len(obj.points_world):
                raise ValueError(f"instance {obj.instance_id}: misaligned capture provenance")
            arrays[f"capture_{obj.instance_id}"] = np.asarray(obj.point_capture, dtype=np.int64)
        if len(obj.point_support) and obj.point_support.shape[0] == obj.points_world.shape[0]:
            arrays[f"support_{obj.instance_id}"] = np.asarray(obj.point_support, dtype=np.float32)
    arrays_file = f"{_ARRAYS_PREFIX}-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}.npz"
    header = {
        "format_version": MAP_FORMAT_VERSION,
        "saved_at": time.time(),
        "next_instance_id": int(object_map._next_id),
        "voxel_size": float(object_map.voxel_size),
        "num_instances": len(records),
        "arrays_file": arrays_file,
        "metadata": dict(metadata or {}),
        "instances": records,
    }
    _atomic_write(path / arrays_file, lambda handle: np.savez_compressed(handle, **arrays))
    _fsync_dir(path)
    _atomic_write(path / MAP_JSON, lambda handle: handle.write(json.dumps(header, indent=1).encode()))
    _fsync_dir(path)
    # Only collect files in our versioned naming scheme and the legacy fixed
    # name. Users may keep independently named backups in this directory.
    for stale in path.iterdir():
        name = stale.name
        if name == arrays_file:
            continue
        if name == MAP_ARRAYS or _SAVE_FILE.fullmatch(name):
            try:
                stale.unlink()
            except OSError:
                pass
    return path


def load_map(path: str | Path, object_map: ObjectMap, resume: bool = True, validate_header=None) -> dict:
    """Replace ``object_map``'s contents with the map saved at ``path``.

    Returns the saved header (format version, timestamps, metadata, ...).
    With ``resume`` (default) instances are prepared for tracking from a new
    viewpoint, see :func:`prepare_for_resume`; ``resume=False`` restores the
    exact saved state, e.g. for round-trip checks.
    """
    path = Path(path)
    header = json.loads((path / MAP_JSON).read_text())
    if not isinstance(header, dict) or not isinstance(header.get("instances"), list):
        raise ValueError("invalid saved map header")
    version = header.get("format_version")
    if type(version) is not int or version != MAP_FORMAT_VERSION:
        raise ValueError(f"{path}: map format version {version} is not supported (expected {MAP_FORMAT_VERSION})")
    next_id = header.get("next_instance_id", 1)
    if type(next_id) is not int or next_id < 1:
        raise ValueError("invalid saved next instance ID")
    count = header.get("num_instances", len(header["instances"]))
    if type(count) is not int or count != len(header["instances"]):
        raise ValueError("saved instance count disagrees with map")
    metadata = header.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("invalid saved map metadata")

    objects: dict[int, ObjectInstance] = {}
    arrays_file = Path(str(header.get("arrays_file") or MAP_ARRAYS)).name  # never outside the map directory
    with np.load(path / arrays_file) as arrays:
        for record in header["instances"]:
            instance_id = record["instance_id"]
            if type(instance_id) is not int or instance_id < 0:
                raise ValueError("invalid saved instance ID")
            if instance_id in objects:
                raise ValueError(f"duplicate saved instance ID {instance_id}")
            obj = instance_from_record(
                record,
                arrays[f"points_{instance_id}"],
                arrays[f"log_odds_{instance_id}"],
                arrays[f"membership_{instance_id}"],
            )
            if f"support_{instance_id}" in arrays:
                obj.point_support = np.asarray(arrays[f"support_{instance_id}"], dtype=np.float64)
            key = f"capture_{instance_id}"
            if key in arrays:
                captures = arrays[key]
                if (captures.shape != (len(obj.points_world),) or captures.dtype.kind not in "iu"
                        or np.any(captures < -1)):
                    raise ValueError(f"instance {instance_id}: invalid point capture provenance")
                obj.point_capture = captures.astype(np.int64)
            if (obj.box_capture < -1 or any(i < -1 for i in obj.trajectory_capture)
                    or len(obj.trajectory_capture) not in (0, len(obj.trajectory))
                    or (obj.box_corners is not None and not np.isfinite(obj.box_corners).all())):
                raise ValueError(f"instance {instance_id}: invalid box/trajectory provenance")
            if (obj.obb_state is not None and obj.obb_state.phase in (
                    persistent_obb.ObbPhase.CURRENT,persistent_obb.ObbPhase.RETAINED)
                    and (obj.status not in (ObjectStatus.ACTIVE,ObjectStatus.OCCLUDED) or not len(obj.points_world))):
                raise ValueError("current persistent OBB lacks current object geometry")
            objects[instance_id] = obj

    provenance = metadata.get("pose_provenance")
    for obj in objects.values():
        if obj.obb_state is None:
            continue
        for estimate in (obj.obb_state.estimate,obj.obb_state.candidate):
            if estimate is None:
                continue
            if "world_frame" in metadata and estimate.context.world_frame != metadata["world_frame"]:
                raise ValueError("saved OBB world frame mismatch")
            if provenance is not None and estimate.anchors and (
                    estimate.context.graph_id != provenance["graph_id"]
                    or estimate.context.graph_revision > provenance["revision"]):
                raise ValueError("saved OBB belongs to a different or newer graph")
    if provenance is not None:
        from semantic_mapping.pose_graph import CaptureRegistry
        registry = CaptureRegistry.from_record(provenance)
        used = {i for obj in objects.values()
                for i in (*np.unique(obj.point_capture), obj.box_capture, *obj.trajectory_capture,
                          *persistent_obb.used_anchors(obj.obb_state)) if i >= 0}
        if not used <= registry.captures.keys():
            raise ValueError("saved capture registry does not cover all geometry anchors")
    if validate_header is not None:
        validate_header(header)
    from semantic_mapping import object_records
    for obj in objects.values():
        if resume:
            prepare_for_resume(obj)
        object_records.adopt(obj)
    next_id = max(next_id, max(objects, default=0) + 1)
    object_map.objects, object_map._next_id = objects, next_id
    object_map.discard_prepared_evidence()
    return header
