"""Parallelizable native snapshots with short-lived registered semantic history.

Each frame's geometry and current camera evidence can be computed independently.
Only reconciliation of surviving odometry-frame voxels and surface IDs is
sequential. Old points are never accumulated into the current scan.
"""
from dataclasses import replace
import numpy as np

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
        discontinuity = (self.previous_stamp is not None and
                         (stamp <= self.previous_stamp or stamp-self.previous_stamp > .6))
        if registered and self.previous_pose is not None:
            motion = np.linalg.inv(self.previous_pose) @ world_from_lidar
            if np.linalg.norm(motion[:3,3]) > 2. or np.trace(motion[:3,:3]) < 1.5:
                discontinuity = True
        if discontinuity or not registered:
            self.reset()
        if registered:
            # A stable semantic vocabulary is necessary when fresh frame
            # pipelines assign IDs in different detection orders.
            lookup = {label: ident for ident,label in self.labels.items()}
            map_ids = np.zeros(max(pipeline.labels)+1,np.int32)
            for ident,label in pipeline.labels.items():
                if label not in lookup:
                    if len(self.labels) >= self.config.max_labels:
                        raise ValueError("registered semantic vocabulary at capacity")
                    new_id = len(self.labels)
                    self.labels[new_id] = label
                    lookup[label] = new_id
                map_ids[ident] = lookup[label]
            pipeline.semantic = map_ids[pipeline.semantic]
            pipeline.labels = dict(self.labels)
            if self.previous is not None:
                cells, regions, semantic, confidence, label_stamp, next_region = self.previous
                old,new = _cell_match(cells,pipeline.cells,use_native=pipeline.config.native_kernels)
                old_regions = np.full(len(pipeline.cells),-1,np.int32)
                old_regions[new] = regions[old]
                pipeline._next_region = next_region
                pipeline.regions,pipeline._next_region = pipeline._stable_regions(pipeline.regions,old_regions)
                # Fresh evidence always wins. Unknown can retain a label only
                # for an identical surviving registered voxel within the TTL.
                keep = ((pipeline.semantic[new] == 0) & (semantic[old] > 0) &
                        (stamp-label_stamp[old] <= self.config.label_ttl_sec))
                old,new = old[keep],new[keep]
                pipeline.semantic[new] = semantic[old]
                pipeline.confidence[new] = confidence[old]
                pipeline.label_stamp[new] = label_stamp[old]
            self.previous = (pipeline.cells,pipeline.regions,pipeline.semantic,
                             pipeline.confidence,pipeline.label_stamp,pipeline._next_region)
            self.previous_pose = world_from_lidar
            self.previous_stamp = stamp
        result = pipeline.result()
        result.stats["registered_snapshot"] = registered
        return result

    def update(self, xyz, stamp, intrinsics, camera_stamp, camera_from_lidar,
               detections, world_from_lidar=None, world_from_camera=None):
        pipeline = self.prepare(xyz,stamp,world_from_lidar,world_from_camera)
        self.annotate(pipeline,intrinsics,camera_stamp,camera_from_lidar,detections,
                      world_from_lidar,world_from_camera)
        return self.reconcile(pipeline,world_from_lidar,world_from_camera)
