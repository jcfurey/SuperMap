"""Cross-camera identities depend on world geometry, not coincident image pixels."""
import numpy as np

from semantic_mapping.pipeline import PipelineConfig, SemanticMappingPipeline
from semantic_mapping.tracking import current_bbox
from semantic_mapping.types import CameraIntrinsics, Detection2D, Observation, StampedPose

INTRINSICS = CameraIntrinsics(fx=100., fy=100., cx=80., cy=60., width=160, height=120)


def observation(stamp, camera, translation=0., depth=True, score=.9, evaluated=True):
    pose = np.eye(4)
    pose[0, 3] = translation
    # The same fixed world plane projects to different pixel coordinates.
    x = int(60 - 50 * translation)
    mask = np.zeros((120, 160), bool)
    mask[40:80, x:x+40] = True
    readings = np.zeros(mask.shape)
    readings[mask] = 2.
    return Observation(stamp, StampedPose(stamp, pose), INTRINSICS,
                       depth=readings if depth else None,
                       detections=[Detection2D(np.array([x, 40, x+40, 80.]), "chair", score, mask)],
                       detections_evaluated=evaluated, camera_id=camera)


def test_cross_camera_world_association_and_independent_filter_state():
    pipeline = SemanticMappingPipeline(PipelineConfig(ground_exclusion=False))
    first = pipeline.process_frame(observation(1., "left"))
    second = pipeline.process_frame(observation(1.2, "right", .6))
    assert first.detection_instance_ids == second.detection_instance_ids == [1]
    assert len(second.objects) == 1
    assert second.objects[0].hits == 2
    left = pipeline._camera_tracks[(1, "left")]
    right = pipeline._camera_tracks[(1, "right")]
    np.testing.assert_allclose(current_bbox(left[0]), [60, 40, 100, 80])
    np.testing.assert_allclose(current_bbox(right[0]), [30, 40, 70, 80])
    assert left[1] == 1. and right[1] == 1.2
    assert pipeline.process_frame(observation(1.4, "left")).detection_instance_ids == [1]
    pipeline.begin_new_epoch()
    assert not pipeline._camera_tracks
    assert pipeline.process_frame(observation(.1, "rear")).detection_instance_ids == [1]


def test_equal_pixels_without_geometry_do_not_associate_across_streams():
    pipeline = SemanticMappingPipeline()
    assert pipeline.process_frame(observation(1., "left", depth=False)).detection_instance_ids == [1]
    assert pipeline.process_frame(observation(1.2, "rear", depth=False)).detection_instance_ids == [2]
    assert pipeline.process_frame(observation(1.4, "left", depth=False)).detection_instance_ids == [1]
    assert pipeline.process_frame(observation(1.6, "rear", depth=False)).detection_instance_ids == [2]


def test_weak_camera_corroborates_geometry_without_starting_instances():
    pipeline = SemanticMappingPipeline(PipelineConfig(ground_exclusion=False))
    weak = observation(1., "thermal", score=.9, evaluated=False)
    assert pipeline.process_frame(weak).detection_instance_ids == [-1]
    assert pipeline.process_frame(observation(1.2, "left")).detection_instance_ids == [1]
    weak = observation(1.4, "thermal", .6, score=.2, evaluated=False)
    assert pipeline.process_frame(weak).detection_instance_ids == [1]
    assert len(pipeline.object_map.objects) == 1



def test_source_track_id_is_only_a_same_camera_hint_and_requires_depth_consistency():
    pipeline = SemanticMappingPipeline(PipelineConfig(ground_exclusion=False))
    first = observation(1., "left")
    first.detections[0].track_id = 11
    assert pipeline.process_frame(first).detection_instance_ids == [1]
    # Same source number in a different camera with no world geometry is
    # not evidence of identity.
    other = observation(1.2, "rear", depth=False)
    other.detections[0].track_id = 11
    assert pipeline.process_frame(other).detection_instance_ids == [2]
    # A same-stream source hint bridges image motion at a reduced mapping
    # rate when intervening images already maintained the source track.
    revisit = observation(1.4, "rear", .8, depth=False)
    revisit.detections[0].track_id = 11
    assert pipeline.process_frame(revisit).detection_instance_ids == [2]
    # But a source ID cannot merge inconsistent measured 3D geometry.
    distant = observation(1.6, "left")
    distant.depth[distant.depth > 0] = 8.
    distant.detections[0].track_id = 11
    assert pipeline.process_frame(distant).detection_instance_ids == [3]


def test_unlocalized_track_is_not_confirmed_or_aged_by_foreign_camera():
    pipeline = SemanticMappingPipeline()
    a = observation(1., "left", depth=False)
    a.depth = np.zeros((120, 160))
    a.detections[0].track_id = 1
    pipeline.process_frame(a)
    a = observation(1.2, "left", depth=False)
    a.depth = np.zeros((120, 160))
    a.detections[0].track_id = 1
    result = pipeline.process_frame(a)
    assert result.objects[0].status.value == "tentative"
    b = observation(1.4, "right")
    pipeline.process_frame(b)
    assert pipeline.object_map.objects[1].missed_detection_frames == 0
    assert pipeline.object_map.objects[1].status.value == "tentative"


def test_low_reliability_mask_does_not_change_confirmed_geometry():
    pipeline = SemanticMappingPipeline(PipelineConfig(
        ground_exclusion=False, min_geometry_voxels=3, min_geometry_hits=2,
        min_geometry_camera_weight=.5, bbox_min_support=2))
    for stamp in (1., 1.2):
        sample = observation(stamp, "left")
        sample.capture_id = int(stamp * 10)
        pipeline.process_frame(sample)
    obj = pipeline.object_map.objects[1]
    points = obj.points_world.copy()
    support = obj.point_support.copy()
    capture = obj.point_capture.copy()
    box = obj.bbox3d.copy()
    stamp = obj.geometry_stamp
    weak = observation(1.4, "thermal", .6, score=.2, evaluated=False)
    weak.geometry_weight = .25
    weak.capture_id = 500
    assert pipeline.process_frame(weak).detection_instance_ids == [1]
    np.testing.assert_array_equal(obj.points_world, points)
    np.testing.assert_array_equal(obj.point_capture, capture)
    np.testing.assert_array_equal(obj.point_support, support)
    np.testing.assert_array_equal(obj.bbox3d, box)
    assert obj.geometry_stamp == stamp
    assert obj.geometry_hits == 2
