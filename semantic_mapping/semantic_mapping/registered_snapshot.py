"""Parallelizable native snapshots with short-lived registered semantic history.

Each frame's geometry and current camera evidence can be computed independently.
Only reconciliation of surviving odometry-frame voxels and surface IDs is
sequential. Old points are never accumulated into the current scan.
"""
import copy
from dataclasses import replace

import numpy as np

from semantic_mapping import native
from semantic_mapping.dense_cloud import CameraLabels, DenseCloudConfig, DenseCloudPipeline, _cell_match


class RegisteredSnapshot:
    def __init__(self, config=None, ttl_s=.4):
        if ttl_s < 0 or not np.isfinite(ttl_s):
            raise ValueError("registered label lifetime must be nonnegative")
        self.config = replace(config or DenseCloudConfig(), input_mode="snapshot",
                              label_ttl_sec=ttl_s, incremental_segmentation=False)
        self.reset()

    def reset(self):
        self.previous = None
        self.previous_pose = None
        self.previous_stamp = None
        self.labels = {0: "unknown"}

    def prepare(self, xyz, stamp, world_from_lidar=None, world_from_camera=None):
        """Thread-safe independent native surface computation."""
        registered = world_from_lidar is not None and world_from_camera is not None
        pipeline = DenseCloudPipeline(self.config)
        pipeline.update(xyz, stamp, world_from_lidar if registered else None, return_result=False)
        return pipeline

    @staticmethod
    def annotate(pipeline, intrinsics, camera_stamp, camera_from_lidar, detections,
                 world_from_lidar=None, world_from_camera=None):
        """Thread-safe current-scan annotation, with the exact camera pose."""
        registered = world_from_lidar is not None and world_from_camera is not None
        pipeline.annotate(CameraLabels(camera_stamp, intrinsics,
                         world_from_camera if registered else np.linalg.inv(camera_from_lidar),
                         detections, source="yoloe"), return_result=False)
        return pipeline

    def reconcile(self, pipeline, world_from_lidar=None, world_from_camera=None):
        """Call once per scan in capture order; cost is linear voxel matching."""
        registered = world_from_lidar is not None and world_from_camera is not None
        stamp = pipeline.stamp
        if not registered:
            result = pipeline.result()
            self.reset()
            result.stats["registered_snapshot"] = False
            return result

        pose = np.array(world_from_lidar, dtype=np.float64, copy=True)
        discontinuity = (self.previous_stamp is not None and
                         (stamp <= self.previous_stamp or stamp > self.previous_stamp + .6))
        if self.previous_pose is not None:
            # Relative translation length is rotation invariant. Subtract
            # translations before rotating to avoid cancellation at large offsets.
            delta = pose[:3, 3] - self.previous_pose[:3, 3]
            rotation = self.previous_pose[:3, :3].T @ pose[:3, :3]
            if np.linalg.norm(delta) > 2. or np.trace(rotation) < 1.5:
                discontinuity = True
        previous = None if discontinuity else self.previous
        labels = {0: "unknown"} if discontinuity else dict(self.labels)
        lookup = {label: ident for ident, label in labels.items()}
        # Different detection orders can assign different frame-local IDs.
        # Validate and stage all additions before publishing any of them.
        # Imported vocabularies can be sparse. Compact them before lookup
        # so a large semantic ID does not dictate the allocation size.
        semantic_ids = pipeline.semantic
        sparse = max(pipeline.labels, default=-1) >= len(pipeline.labels)
        if sparse:
            keys = np.array(sorted(pipeline.labels))
            index = np.searchsorted(keys, semantic_ids)
            if (index >= len(keys)).any() or not np.array_equal(keys[index], semantic_ids):
                raise ValueError("unmapped snapshot label")
            semantic_ids = index.astype(np.int32)
            rank = {key: i for i, key in enumerate(keys)}
        map_ids = np.full(len(pipeline.labels), -1, np.int32)
        for ident, label in pipeline.labels.items():
            if ident < 0:
                raise ValueError("negative snapshot label ID")
            if label not in lookup:
                if len(labels) >= self.config.max_labels:
                    raise ValueError("registered semantic vocabulary at capacity")
                lookup[label] = len(labels)
                labels[lookup[label]] = label
            map_ids[rank[ident] if sparse else ident] = lookup[label]
        if pipeline.labels.get(0) != "unknown":
            raise ValueError("expected unknown snapshot label at ID zero")

        # All writable arrays are newly allocated. Geometry remains shared
        # and read-only during this transaction, including result generation.
        staged = copy.copy(pipeline)
        staged.labels = labels
        kernels = native.persistent_kernels if pipeline.config.native_kernels else None
        if (previous is not None and native.native_output and native.voxel_kernels is not None
                and hasattr(kernels, "reconcile_registered")):
            (staged.regions, staged.semantic, staged.confidence, staged.label_stamp,
             staged._next_region) = kernels.reconcile_registered(
                *previous, pipeline.cells, pipeline._compact_components(pipeline.regions),
                semantic_ids, pipeline.confidence, pipeline.label_stamp, map_ids, stamp, self.config.label_ttl_sec)
        else:
            if len(semantic_ids) and (semantic_ids.min() < 0 or semantic_ids.max() >= len(map_ids)):
                raise ValueError("unmapped snapshot label")
            staged.semantic = map_ids[semantic_ids]
            if previous is not None:
                cells, regions, semantic, confidence, label_stamp, staged._next_region = previous
                old, new = _cell_match(cells, pipeline.cells, use_native=pipeline.config.native_kernels)
                old_regions = np.full(len(pipeline.cells), -1, np.int32)
                old_regions[new] = regions[old]
                staged.regions, staged._next_region = staged._stable_regions(pipeline.regions, old_regions)
                # A current observation always takes precedence over retained evidence.
                keep = ((staged.semantic[new] == 0) & (semantic[old] > 0) &
                        (stamp <= label_stamp[old] + self.config.label_ttl_sec))
                old, new = old[keep], new[keep]
                staged.confidence = pipeline.confidence.copy()
                staged.label_stamp = pipeline.label_stamp.copy()
                staged.semantic[new] = semantic[old]
                staged.confidence[new] = confidence[old]
                staged.label_stamp[new] = label_stamp[old]
        result = staged.result()
        result.stats["registered_snapshot"] = True
        pipeline.labels = dict(labels)
        pipeline.regions, pipeline._next_region = staged.regions, staged._next_region
        pipeline.semantic, pipeline.confidence, pipeline.label_stamp = staged.semantic, staged.confidence, staged.label_stamp
        self.previous = (staged.cells, staged.regions, staged.semantic, staged.confidence,
                         staged.label_stamp, staged._next_region)
        self.labels, self.previous_pose, self.previous_stamp = labels, pose, stamp
        return result

    def update(self, xyz, stamp, intrinsics, camera_stamp, camera_from_lidar,
               detections, world_from_lidar=None, world_from_camera=None):
        pipeline = self.prepare(xyz,stamp,world_from_lidar,world_from_camera)
        self.annotate(pipeline,intrinsics,camera_stamp,camera_from_lidar,detections,
                      world_from_lidar,world_from_camera)
        return self.reconcile(pipeline,world_from_lidar,world_from_camera)
