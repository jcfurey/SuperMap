"""Immutable, bounded source scans for lossless pose-graph revoxelization.

A map generation is a view of the source returns. A move can change both the
set of occupied cells and which capture supplies each visible representative.
Only direct, measured evidence is archived. A new surface region, a copied
historical label or an inferred neighbor label never becomes a measurement.
"""

from dataclasses import dataclass, replace

import numpy as np

from semantic_mapping import native
from semantic_mapping.dense_cloud import _cell_keys, rigid_transform, transform_world_points


_EMPTY = tuple(np.empty(0, dtype=t) for t in (np.int64, np.int32, np.float32, np.float64))
_BATCH_ROWS = 262_144


@dataclass(frozen=True)
class Scan:
    capture: int
    xyz: np.ndarray
    pose: np.ndarray
    # Original odom_from_world and world_from_cloud, in recorded order.
    origin: tuple | None
    evidence: tuple = _EMPTY
    single_row: int | None = None

    def kernel_input(self, previous):
        if self.single_row is None:
            return self.xyz, self.pose, previous, self.capture, *self.evidence
        # Match transform_world_points for a single finite row. The local
        # BLAS may round GEMV differently from the native batch dot product.
        # Encode both exact results as translations of zero, preserving the
        # original row index, invalid rows and the native path for other scans.
        row = self.single_row
        point = self.xyz[row:row+1]
        xyz = self.xyz.copy()
        xyz[row] = 0.

        def translation(transform):
            result = np.eye(4)
            result[:3, 3] = transform_world_points(point, transform, use_native=False)[0]
            return result

        return xyz, translation(self.pose), translation(previous), self.capture, *self.evidence

    def expire(self, now, ttl):
        live = now <= self.evidence[3] + ttl
        if live.all():
            return self
        return replace(self, evidence=tuple(col[live] for col in self.evidence))

    def move(self, delta, applied):
        if self.origin is not None and applied is not None:
            # Match the original observation's matrix multiplication order.
            pose = applied @ self.origin[0] @ self.origin[1]
        else:
            pose = rigid_transform(delta) @ self.pose
        return replace(self, pose=rigid_transform(pose))

    def measure(self, raw_rows, map_rows, pipeline):
        """Attach each accepted voxel observation to exactly one source return."""
        keep = ~np.isin(self.evidence[0], raw_rows)
        valid = pipeline.semantic[map_rows] > 0
        selected = map_rows[valid]
        new = (raw_rows[valid], pipeline.semantic[selected], pipeline.confidence[selected],
               pipeline.label_stamp[selected])
        records = [np.concatenate((old[keep], col)) for old, col in zip(self.evidence, new)]
        order = np.argsort(records[0])
        return replace(self, evidence=tuple(col[order] for col in records))


def _lookup(cells, points, size):
    scaled = np.floor(points / size)
    if not np.isfinite(scaled).all() or np.any(np.abs(scaled) >= 2**62):
        raise ValueError("corrected geometry exceeds voxel index range")
    keys = _cell_keys(cells)
    sought = _cell_keys(scaled.astype(np.int64))
    rank = np.searchsorted(keys, sought)
    valid = np.flatnonzero(rank < len(keys))
    valid = valid[keys[rank[valid]] == sought[valid]]
    result = np.full(len(points), -1, np.int64)
    result[valid] = rank[valid]
    return result


def _reduce_reference(parts, capacity):
    """Keep the same winner for each cell regardless of batch boundaries."""
    columns = tuple(np.concatenate(c) for c in zip(*parts))
    cells, _, _, _, labels, scores, stamps, frames = columns
    # Stable sorting leaves exact ties in original scan and return order.
    keys = _cell_keys(cells)
    order = np.lexsort((np.where(labels == 0, -frames, 0), -stamps, -scores, labels == 0, keys))
    winners = order[np.r_[True, keys[order[1:]] != keys[order[:-1]]]] if len(order) else order
    if len(winners) > capacity:
        raise ValueError(f"map needs {len(winners)} voxels; max_map_voxels={capacity}")
    return tuple(col[winners] for col in columns)


def _project_reference(scans, old, config, now):
    """Portable oracle for the native sort and reduction."""
    size = config.voxel_size
    parts, batches = [], []
    pending = 0
    for k, (scan, before) in enumerate(zip(scans, old._history.scans)):
        points = transform_world_points(scan.xyz, scan.pose, use_native=False)
        rows = np.flatnonzero(np.isfinite(scan.xyz).all(axis=1))
        scaled = np.floor(points[rows] / size)
        if not np.isfinite(scaled).all() or np.any(np.abs(scaled) >= 2**62):
            raise ValueError("corrected geometry exceeds voxel index range")
        ids, labels, scores, stamps = scan.evidence
        live = (now <= stamps + config.label_ttl_sec) if config.label_ttl_sec else np.ones(len(ids), bool)
        n = len(scan.xyz)
        semantic, confidence = np.zeros(n, np.int32), np.zeros(n, np.float32)
        stamp = np.full(n, -np.inf)
        semantic[ids[live]], confidence[ids[live]], stamp[ids[live]] = labels[live], scores[live], stamps[live]
        previous = transform_world_points(scan.xyz, before.pose, use_native=False)
        parts.append((scaled.astype(np.int64), points[rows], previous[rows],
                      np.full(len(rows), scan.capture, np.int64), semantic[rows],
                      confidence[rows], stamp[rows], np.full(len(rows), k, np.int64)))
        pending += n
        if pending >= _BATCH_ROWS or k + 1 == len(scans):
            # Merge runs of equal size like a binary counter. Avoid building
            # full per-return label and coordinate arrays for the entire route.
            winners = _reduce_reference(parts, config.max_map_voxels)
            parts.clear()
            pending = level = 0
            while batches and batches[-1][0] == level:
                winners = _reduce_reference((batches.pop()[1], winners), config.max_map_voxels)
                level += 1
            batches.append((level, winners))
    while len(batches) > 1:
        later = batches.pop()[1]
        batches[-1] = (0, _reduce_reference((batches[-1][1], later), config.max_map_voxels))
    cells, xyz, prior, owners, labels, scores, stamps, _ = batches[0][1]
    previous = _lookup(old.cells, prior, size)
    raw = np.isfinite(points).all(axis=1)
    mapping = np.full(len(raw), -1, np.int64)
    mapping[raw] = _lookup(cells, points[raw], size)
    return cells, xyz, owners, labels, scores, stamps, previous, mapping


@dataclass(frozen=True)
class ScanHistory:
    scans: tuple = ()
    points: int = 0
    ttl: float = 0.
    # Low-level callers can edit public label arrays directly. In ROS the
    # compact camera vote supplies the actual changed rows without a map copy.
    baseline: tuple | None = None

    def watch(self, pipeline):
        if not self.scans or self.scans[-1].origin is not None:
            return self
        return replace(self, baseline=(pipeline.semantic.copy(), pipeline.confidence.copy(),
                                       pipeline.label_stamp.copy()))

    def _edits(self, pipeline):
        if self.baseline is None:
            return self.scans
        labels, scores, stamps = self.baseline
        changed = ((labels != pipeline.semantic) | (scores != pipeline.confidence)
                   | (stamps != pipeline.label_stamp))
        if not changed.any():
            return self.scans
        scans = list(self.scans)
        for k in range(len(scans) - 1, -1, -1):
            scan = scans[k]
            wanted = np.flatnonzero(changed & (pipeline.capture_ids == scan.capture))
            if not len(wanted):
                continue
            world = transform_world_points(scan.xyz, scan.pose, use_native=pipeline.config.native_kernels)
            # Match the saved representative, including a label winner that
            # was not the first return after a previous correction.
            finite = np.flatnonzero(np.isfinite(world).all(axis=1))
            keys = np.ascontiguousarray(world[finite]).view("V24").ravel()
            target = np.ascontiguousarray(pipeline.points[wanted]).view("V24").ravel()
            _, raw, ix = np.intersect1d(keys, target, return_indices=True)
            scans[k] = scan.measure(finite[raw], wanted[ix], pipeline)
            changed[wanted[ix]] = False
            if not changed.any():
                break
        if changed.any():
            raise ValueError("edited voxel has no archived source return")
        return tuple(scans)

    def _current(self, pipeline):
        scans = self._edits(pipeline)
        ttl = pipeline.config.label_ttl_sec
        # TTL is runtime-configurable. Before relaxing it, permanently
        # discard observations already expired at the last committed stamp.
        if self.ttl and (not ttl or ttl > self.ttl):
            scans = tuple(s.expire(pipeline.stamp, self.ttl) for s in scans)
        return scans

    def append(self, pipeline, xyz, pose, capture, origin):
        scans = self._current(pipeline)
        count = self.points + len(xyz)
        if not scans and len(pipeline.cells):
            # A low-level caller may seed static, unanchored cells first.
            static = Scan(-1, pipeline.points.copy(), np.eye(4), None)
            rows = np.flatnonzero(pipeline.semantic > 0)
            scans = (static.measure(rows, rows, pipeline),)
            count += len(static.xyz)
        if count > pipeline.config.max_history_points:
            raise ValueError(f"scan history needs {count} returns; max_history_points={pipeline.config.max_history_points}")
        if len(scans) >= 100_000:
            raise ValueError("capture provenance capacity exceeded")
        if origin is not None:
            origin = tuple(rigid_transform(t).copy() for t in origin)
        finite = np.isfinite(xyz).all(axis=1)
        single = int(finite.argmax()) if np.count_nonzero(finite) == 1 else None
        scan = Scan(int(capture), np.array(xyz, dtype=np.float64, order="C", copy=True),
                    pose.copy(), origin, single_row=single)
        return ScanHistory(scans + (scan,), count, pipeline.config.label_ttl_sec)

    def observe(self, pipeline, sources):
        if not self.scans:
            return self
        rows = np.flatnonzero(pipeline._input_map >= 0)
        rows = rows[sources[pipeline._input_map[rows]] != 0]
        if not len(rows):
            return self
        cells, first = np.unique(pipeline._input_map[rows], return_index=True)
        scan = self.scans[-1].measure(rows[first], cells, pipeline)
        return replace(self, scans=self.scans[:-1] + (scan,))

    def project(self, pipeline, deltas, placements):
        original = self._current(pipeline)
        scans = tuple(s.move(deltas[s.capture], placements[s.capture].applied if s.capture in placements else None)
                      if s.capture in deltas else s for s in original)
        cfg = pipeline.config
        kernels = native.pose_kernels if cfg.native_kernels else None
        mode = native.dot_mode() if kernels is not None else None
        if (mode is not None and hasattr(kernels, "project_scan_history")
                and native.voxel_kernels is not None):
            inputs = [s.kernel_input(old.pose) for s, old in zip(scans, original)]
            arrays = kernels.project_scan_history(inputs, pipeline.cells, cfg.voxel_size, cfg.max_map_voxels,
                                                  mode, pipeline.stamp, cfg.label_ttl_sec, cfg.workers,
                                                  native.persistent_geometry == "cuda")
        else:
            arrays = _project_reference(scans, pipeline, cfg, pipeline.stamp)
        raw = transform_world_points(scans[-1].xyz, scans[-1].pose, use_native=cfg.native_kernels)
        return ScanHistory(scans, self.points, cfg.label_ttl_sec), arrays, raw
