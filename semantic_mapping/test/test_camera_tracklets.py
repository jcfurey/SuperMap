"""Cross-camera identities depend on world geometry, not coincident image pixels."""
import numpy as np
import pytest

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


@pytest.mark.parametrize("fill,complete", [(0, False), (2, False), (0, True)])
def test_filled_and_completed_points_cannot_supply_measured_voxels(fill, complete):
    pipeline = SemanticMappingPipeline(PipelineConfig(
        ground_exclusion=False, depth_fill_radius_px=fill, min_geometry_voxels=3,
        min_geometry_hits=2, min_hits_to_confirm=2, voxel_size=.05,
        mask_completion_labels=["chair"] if complete else [], mask_completion_min_returns=1))
    for stamp in (1., 1.2):
        obs = observation(stamp, "left")
        obs.depth.fill(0)
        obs.depth[60, 80] = 10.
        obj = pipeline.process_frame(obs).objects[0]
        assert obj.geometry_hits == 0 and not len(obj.points_world)
        assert obj.status.value == "tentative"
    for stamp in (1.4, 1.6):
        obs = observation(stamp, "left")
        obs.depth.fill(0)
        obs.depth[60, [70, 80, 90]] = 10.
        obj = pipeline.process_frame(obs).objects[0]
    assert obj.status.value == "active" and obj.geometry_hits == 2
    assert len(obj.points_world) > 3 if fill or complete else len(obj.points_world) == 3


def test_held_mask_keeps_track_without_confirming_geometry_or_direction():
    from semantic_mapping.oriented_boxes import ObbPolicy
    from semantic_mapping.persistent_obb import ObbContext, ObbPhase, ObbTemporalPolicy
    from semantic_mapping.temporal_masks import TemporalMaskStabilizer

    pipeline = SemanticMappingPipeline(PipelineConfig(
        ground_exclusion=False, min_geometry_voxels=3, min_hits_to_confirm=1, voxel_size=.05))
    pipeline.enable_persistent_obb(ObbPolicy(), ObbTemporalPolicy(), ObbContext("map", "graph", 1))
    tracker = TemporalMaskStabilizer()
    image = np.zeros((120, 160, 3), np.uint8)
    for i, stamp in enumerate((1., 1.1, 1.2)):
        obs = observation(stamp, "left")
        obs.pose.T_world_from_frame[:3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]
        obs.capture_id = 10 + i
        obs.detections = tracker.update(image, stamp, [] if i == 1 else obs.detections)
        assert obs.detections[0].observed == (i != 1)
        if i == 1:
            assert SemanticMappingPipeline().process_frame(obs).detection_instance_ids == [-1]
        result = pipeline.process_frame(obs)
        assert result.detection_instance_ids == [1]
        obj = result.objects[0]
        if i < 2:
            assert obj.hits == obj.geometry_hits == obj.obb_state.pending_hits == 1
            assert obj.obb_state.phase == ObbPhase.PROVISIONAL
            assert obj.geometry_stamp == obj.latest_stamp == 1.
        else:
            assert obj.geometry_hits == 2 and obj.obb_state.phase == ObbPhase.CURRENT


def test_first_frame_respects_point_budget_and_keeps_arrays_aligned():
    cfg = PipelineConfig(max_points_per_object=10, ground_exclusion=False, bbox_min_support=2)
    points = []
    for _ in range(2):
        pipeline = SemanticMappingPipeline(cfg)
        obs = observation(1., "left")
        obs.capture_id = 42
        obj = pipeline.process_frame(obs).objects[0]
        assert len(obj.points_world) == len(obj.point_support) == len(obj.point_capture) == 10
        assert len(obj.point_log_odds) == len(obj.point_membership) == 10
        assert np.all(obj.point_capture == 42) and np.all(obj.point_support == 1)
        points.append(obj.points_world)
    np.testing.assert_array_equal(*points)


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
