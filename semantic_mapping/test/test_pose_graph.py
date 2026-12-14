"""Historical corrections are per capture, not a global transform or new evidence."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from semantic_mapping.dense_cloud import DenseCloudConfig, DenseCloudPipeline
from semantic_mapping.pipeline import SemanticMappingPipeline, PipelineConfig
from semantic_mapping.pose_graph import CaptureRegistry, CorrectionField, CaptureNotPlaced, matched_transform
from semantic_mapping.types import ObjectStatus


def pose(x=0., y=0., yaw=0.):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    t[:3, 3] = [x, y, 0.]
    return t


def field(revision, first, last):
    return CorrectionField(revision, "map", "odom", {0: 1.},
                           [(0, 1., first), (0, 3., last)])


def test_interpolate_per_session_and_never_reuse_previous_session():
    f = CorrectionField(2, "map", "odom", {0: 1., 1: 5.},
                        [(0, 1., pose()), (0, 3., pose(4., yaw=90)), (1, 6., pose(20.))])
    np.testing.assert_allclose(f.at(2.), pose(2., yaw=45), atol=1e-8)
    np.testing.assert_allclose(f.at(4.), pose(4., yaw=90), atol=1e-8)
    np.testing.assert_allclose(f.at(6.), pose(20.))
    assert f.at(6., 0) is None
    with pytest.raises(CaptureNotPlaced):
        matched_transform(f, 5.1, "odom", pose())
    unplaced = CorrectionField(3, "map", "odom", {0: 1., 1: 5.}, [(0, 1., pose())])
    with pytest.raises(CaptureNotPlaced):
        matched_transform(unplaced, 7., "odom", pose())


def test_registry_is_idempotent_and_captures_actual_previous_correction():
    reg = CaptureRegistry()
    # Initially fused using nonidentity correction, not identity.
    a = reg.register(1., 0, pose(1.))
    b = reg.register(3., 0, pose(-2.))
    f = field(2, pose(4.), pose(3.))
    d, updates = reg.plan(f, [a, b])
    np.testing.assert_allclose(d[a], pose(3.))
    np.testing.assert_allclose(d[b], pose(5.))
    reg.commit(updates, [a, b])
    assert reg.plan(f, [a, b]) == ({}, {})
    d, _ = reg.plan(field(3, pose(7.), pose(1.)), [a, b])
    np.testing.assert_allclose(d[a], pose(3.))
    np.testing.assert_allclose(d[b], pose(-2.))


def test_zero_tolerances_compare_absolute_placements_including_tiny_grid_crossing():
    reg = CaptureRegistry()
    graph = field(2, pose(-1.e-180), pose(2., yaw=33.))
    a = reg.register(1., 0, pose())
    b = reg.register(3., 0, graph.at(3.))
    options = dict(translation_tol=0., rotation_tol=0.)
    delta, changes = reg.plan(graph, [a, b], **options)
    assert set(delta) == {a}
    assert np.floor(changes[a].applied[0, 3]) == -1
    reg.commit(changes, [a, b])
    assert reg.plan(graph, [a, b], **options) == ({}, {})


def test_dense_voxels_rebin_labels_and_provenance_without_new_evidence():
    p = DenseCloudPipeline(DenseCloudConfig(voxel_size=.1, input_mode="scan", min_region_voxels=1))
    p.update(np.array([[0.03, 0., 1.], [.23, 0., 1.]]), 1., capture_id=10)
    p.labels[1] = "chair"
    p.semantic[:] = 1
    p.confidence[:] = .8
    p.label_stamp[:] = 1.
    p.update(np.array([[3.03, 0., 1.], [3.23, 0., 1.]]), 2., capture_id=11)
    p.labels[2] = "pole"
    p.semantic[p.capture_ids == 11] = 2
    p.confidence[p.capture_ids == 11] = .6
    p.label_stamp[p.capture_ids == 11] = 2.
    assert p.apply_pose_corrections({10: pose(5.), 11: pose(-1.)})
    assert p.stamp == 2.
    np.testing.assert_allclose(p.points[p.capture_ids == 10, 0], [5.03, 5.23])
    np.testing.assert_allclose(p.points[p.capture_ids == 11, 0], [2.03, 2.23])
    assert p.semantic[p.capture_ids == 10].tolist() == [1, 1]
    np.testing.assert_allclose(p.confidence[p.capture_ids == 10], .8)
    np.testing.assert_allclose(p.result().points_world[:, 0], [2.03, 2.23])
    assert p.result().semantic_ids.tolist() == [2, 2]
    # Moving one capture into an occupied voxel keeps stronger direct evidence.
    assert p.apply_pose_corrections({11: pose(3.)})
    assert len(p.points) == 2
    assert p.semantic.tolist() == [1, 1]
    assert p.capture_ids.tolist() == [10, 10]


def test_object_per_point_corrections_keep_evidence_identity_and_history():
    p = SemanticMappingPipeline(PipelineConfig(voxel_size=.05, ground_exclusion=False))
    m = p.object_map
    m.capture_id = 10
    obj = m.spawn(np.array([1., 1., 4., 4.]), np.array([[.1, 0., 1.], [.3, 0., 1.]]), "chair", .9, 1.)
    m.capture_id = 11
    m._fuse_points(obj, np.array([[.5, 0., 1.], [.7, 0., 1.]]))
    obj.status = ObjectStatus.ACTIVE
    obj.hits = 4
    obj.trajectory = [(1., np.array([.2, 0., 1.]), "active"), (2., np.array([.6, 0., 1.]), "active")]
    obj.trajectory_capture = [10, 11]
    obj.point_log_odds[:] = np.arange(len(obj.points_world))
    old = obj.points_world.copy()
    odds = obj.point_log_odds.copy()
    captures = obj.point_capture.copy()
    assert p.apply_pose_corrections({10: pose(2.), 11: pose(0., 3.)})
    np.testing.assert_allclose(obj.points_world[captures == 10], old[captures == 10] + [2., 0., 0.])
    np.testing.assert_allclose(obj.points_world[captures == 11], old[captures == 11] + [0., 3., 0.])
    np.testing.assert_array_equal(obj.point_log_odds, odds)
    np.testing.assert_array_equal(obj.point_capture, captures)
    assert obj.instance_id == 1 and obj.hits == 4 and obj.status == ObjectStatus.ACTIVE
    np.testing.assert_allclose(obj.trajectory[0][1], [2.2, 0., 1.])
    np.testing.assert_allclose(obj.trajectory[1][1], [.6, 3., 1.])
    assert p.build_graph().node_ids == [1]
    # Releasing retired points retains a correction-safe oriented box.
    obj.status = ObjectStatus.DISAPPEARED
    m.compact_disappeared(grace_period_frames=0)
    box = obj.bbox3d.copy()
    assert p.apply_pose_corrections({obj.box_capture: pose(yaw=45)})
    assert p.apply_pose_corrections({obj.box_capture: pose(yaw=-45)})
    np.testing.assert_allclose(obj.bbox3d, box, atol=1e-8)
