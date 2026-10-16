"""Disconnected returns must not anchor an object's geometry to the sensor."""
import numpy as np
import pytest

from semantic_mapping.geometry_utils import dominant_spatial_component
from semantic_mapping.object_map import ObjectMap
from semantic_mapping.pipeline import PipelineConfig, SemanticMappingPipeline
from semantic_mapping.types import CameraIntrinsics, Detection2D, ObjectStatus, Observation, StampedPose


def _near_source_case():
    depth = np.zeros((32, 40))
    depth[4:6, 4:12] = 2.
    depth[12:22, 12:22] = 10.
    mask = np.zeros(depth.shape, dtype=bool)
    mask[4:22, 4:22] = True
    detection = Detection2D(np.array([4., 4., 22., 22.]), "person", .9, mask=mask)
    K = np.array([[100., 0., 20.], [0., 100., 16.], [0., 0., 1.]])
    return depth, detection, K


def test_component_selection_separates_same_depth_groups_and_ignores_point_order():
    rng = np.random.default_rng(7)
    body = rng.uniform([0., 0., 10.], [.8, .8, 10.1], (200, 3))
    stray = rng.uniform([5., 0., 10.], [5.2, .2, 10.1], (20, 3))
    points = np.vstack((body, stray))
    for shift in (0., 2e6):  # packed voxel keys and the wide-map fallback
        order = rng.permutation(len(points))
        selected = dominant_spatial_component(points[order] + shift, .5)
        np.testing.assert_array_equal(selected, order < len(body))


def test_component_selection_preserves_connected_objects_longer_than_the_grid_spacing():
    points = np.column_stack((np.arange(30) * .2, np.zeros(30), np.ones(30)))
    assert dominant_spatial_component(points, .5).all()
    assert dominant_spatial_component(np.zeros((0, 3)), .5).shape == (0,)
    assert dominant_spatial_component(points[:1], .5).all()


def test_component_ties_are_deterministic_and_dense_duplicates_count_as_support():
    points = np.array([[3., 0., 1.], [0., 0., 1.]])
    np.testing.assert_array_equal(dominant_spatial_component(points, .5), [False, True])
    # The right-hand group has fewer occupied cells, but more real readings.
    points = np.vstack((points, [3., 0., 1.], [.4, 0., 1.], [3., 0., 1.]))
    np.testing.assert_array_equal(dominant_spatial_component(points, .25), [True, False, True, False, True])


@pytest.mark.parametrize("spacing", [-1., np.nan, np.inf])
def test_invalid_connectivity_spacing_is_rejected(spacing):
    with pytest.raises(ValueError, match="geometry_cluster_voxel_m"):
        PipelineConfig(geometry_cluster_voxel_m=spacing)


@pytest.mark.parametrize("fill_radius", [0, 2])
def test_raw_component_selection_precedes_nearest_depth_and_synthesized_returns(fill_radius):
    depth, detection, K = _near_source_case()
    kwargs = dict(ground_exclusion=False, foreground_depth_gap_m=.75, depth_fill_radius_px=fill_radius)
    original = depth.copy()
    legacy = SemanticMappingPipeline(PipelineConfig(**kwargs))
    wrong = legacy._detection_points_world(detection, depth, K, np.eye(4))
    assert len(wrong) and np.all(wrong[:, 2] == 2.)
    pipeline = SemanticMappingPipeline(PipelineConfig(geometry_cluster_voxel_m=.5, **kwargs))
    points = pipeline._detection_points_world(detection, depth, K, np.eye(4))
    assert len(points) and np.all(points[:, 2] == 10.)
    assert pipeline.object_map.stats["cluster_rejected_points"] == 16
    np.testing.assert_array_equal(depth, original)


def test_corrected_detections_retire_a_visible_old_incidental_instance():
    depth, detection, K = _near_source_case()
    kwargs = dict(ground_exclusion=False, foreground_depth_gap_m=.75)
    legacy = SemanticMappingPipeline(PipelineConfig(**kwargs))
    wrong = legacy._detection_points_world(detection, depth, K, np.eye(4))
    pipeline = SemanticMappingPipeline(PipelineConfig(geometry_cluster_voxel_m=.5, existence_hit_gain=1., **kwargs))
    artifact = pipeline.object_map.spawn(detection.bbox, wrong, "person", .9, 0.)
    artifact.status, artifact.hits, artifact.existence_log_odds = ObjectStatus.ACTIVE, 10, 6.
    artifact.point_log_odds[:] = 4.
    intr = CameraIntrinsics(100., 100., 20., 16., 40, 32)
    for stamp in range(1, 13):
        result = pipeline.process_frame(Observation(float(stamp), StampedPose(float(stamp), np.eye(4)), intr,
                                                    depth=depth, detections=[detection]))
    assert artifact.status == ObjectStatus.DISAPPEARED
    live = [obj for obj in result.objects if obj.status != ObjectStatus.DISAPPEARED]
    assert len(live) == 1 and live[0].bbox3d[2] > 9.
    assert pipeline.object_map.stats["existence_culled"] == 1


def test_accumulated_bounds_drop_disconnected_artifacts_and_preserve_ground_classes(tmp_path):
    rng = np.random.default_rng(8)
    points = np.vstack((rng.uniform([0., 0., 10.], [.8, .8, 10.1], (200, 3)),
                        rng.uniform([5., 0., 10.], [5.2, .2, 10.1], (20, 3))))
    om = ObjectMap(geometry_cluster_voxel_m=.5, geometry_cluster_exempt_labels=["wall"])
    obj = om.spawn(np.array([0., 0., 20., 20.]), points, "chair", .9, 0.)
    assert obj.bbox3d[3] < 1.
    wall = om.spawn(np.array([0., 0., 20., 20.]), points, "wall", .9, 0.)
    assert wall.bbox3d[3] > 5.
    # Loading an older contaminated map with filtering enabled must repair
    # its reported bounds before another detection arrives.
    old = SemanticMappingPipeline(PipelineConfig())
    old.object_map.spawn(np.array([0., 0., 20., 20.]), points, "chair", .9, 0.)
    old.save(tmp_path / "map")
    current = SemanticMappingPipeline(PipelineConfig(geometry_cluster_voxel_m=.5))
    current.load(tmp_path / "map")
    assert current.object_map.objects[1].bbox3d[3] < 1.
