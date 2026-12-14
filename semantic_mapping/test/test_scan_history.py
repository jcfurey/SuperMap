"""Pose changes can separate old collisions, including returns within one scan."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from semantic_mapping import native
from semantic_mapping.dense_cloud import DenseCloudConfig, DenseCloudPipeline, transform_world_points


def pose(x=0., y=0., angle=0.):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("z", angle, degrees=True).as_matrix()
    matrix[:2, 3] = x, y
    return matrix


@pytest.fixture(params=[False, True], ids=["reference", "compiled"])
def pipeline(request):
    if request.param and not hasattr(native.pose_kernels, "project_scan_history"):
        pytest.skip("native scan projection not installed")

    def make(**options):
        mapper = DenseCloudPipeline(DenseCloudConfig(
            input_mode="scan", native_kernels=request.param, voxel_size=1.,
            min_region_voxels=1, workers=2, **options))
        mapper.labels.update({1: "road", 2: "tree"})
        return mapper

    return make


def label(p, index, semantic, confidence, stamp):
    p.semantic[index] = semantic
    p.confidence[index] = confidence
    p.label_stamp[index] = stamp


def test_separate_after_collision_restores_losing_capture_and_evidence(pipeline):
    p = pipeline()
    p.update([[.2, 0, 1]], 1, capture_id=1)
    label(p, 0, 1, .9, 1)
    p.update([[2.2, 0, 1]], 2, capture_id=2)
    label(p, 1, 2, .7, 2)
    for _ in range(3):
        p.apply_pose_corrections({2: pose(-2.)})
        np.testing.assert_array_equal(p.capture_ids, [1])
        np.testing.assert_array_equal(p.semantic, [1])
        p.update([[7., 0, 1]], p.stamp + 1, capture_id=int(p.stamp) + 1)
        assert 2 in p.used_captures()
        p.apply_pose_corrections({2: pose(2.)})
        np.testing.assert_array_equal(p.semantic, [1, 2, 0])
        np.testing.assert_array_equal(p.label_stamp, [1., 2., -np.inf])
        np.testing.assert_allclose(p.confidence, [.9, .7, 0])
        np.testing.assert_array_equal(p.capture_ids[:2], [1, 2])
        # Only the current scan appears in the per-cloud output.
        np.testing.assert_array_equal(p._input_map, [2])
        # Move it onto the stronger measurement before the next loop.
        p.apply_pose_corrections({int(p.stamp): pose(-7.)})


def test_same_scan_and_insertion_collisions_keep_original_raw_points(pipeline):
    p = pipeline()
    source = np.array([[.02, .1, 1], [.99, .1, 1], [np.nan, 0., 0.]])
    p.update(source, 1., capture_id=1)
    source[:2] += 20  # A producer may reuse or mutate its input buffer.
    label(p, 0, 1, .9, 1.)
    p.update([[.6, .1, 1]], 2., capture_id=2)
    assert len(p.cells) == 1 and p.capture_ids[0] == 2
    p.apply_pose_corrections({1: pose(-.5), 2: pose(1.)})
    np.testing.assert_array_equal(p.cells[:, 0], [-1, 0, 1])
    np.testing.assert_allclose(p.points[:, 0], [-.48, .49, 1.6])
    np.testing.assert_array_equal(p.semantic, [1, 0, 0])
    np.testing.assert_array_equal(p._input_map, [2])
    assert p.history_points == 4
    assert not p.apply_pose_corrections({99: pose(8.)})


def test_unseen_replacement_does_not_clone_direct_measurements(pipeline):
    p = pipeline(label_ttl_sec=2.)
    original = (pose(), pose())
    p.update([[.3, 0., 1]], 1., capture_id=1, capture_origin=original)
    label(p, 0, 1, .9, 1.)
    p.record_direct_evidence(np.array([1], np.uint32))
    p.update([[.1, 0., 1]], 2., capture_id=2, capture_origin=original)
    p.record_direct_evidence(np.array([0], np.uint32))
    p.apply_pose_corrections({1: pose(4.)})
    np.testing.assert_array_equal(p.semantic, [0, 1])
    p.update(np.empty((0, 3)), 3., capture_id=3, capture_origin=original)
    p.apply_pose_corrections({1: pose(-4.)})
    assert p.semantic.tolist() == [1]  # TTL includes the deadline.
    p.update(np.empty((0, 3)), 3.1, capture_id=4, capture_origin=original)
    p.apply_pose_corrections({1: pose(4.)})
    np.testing.assert_array_equal(p.semantic, [0, 0])
    assert len(p._input_map) == 0


def test_failed_rebuild_or_post_annotation_failure_cannot_mutate_history(pipeline):
    p = pipeline(max_map_voxels=1, max_history_points=3)
    p.update([[.2, 0., 1]], 1., capture_id=1)
    p.update([[.9, 0., 1]], 2., capture_id=2)
    before = p._history
    with pytest.raises(ValueError, match="max_map_voxels"):
        p.apply_pose_corrections({1: pose(2.)})
    with pytest.raises(ValueError, match="max_history_points"):
        p.update(np.zeros((2, 3)), 3., capture_id=3)
    with pytest.raises(RuntimeError, match="rollback"):
        with p.geometry_transaction():
            p.apply_pose_corrections({1: pose(.1)})
            p.update([[.8, 0., 1]], 3., capture_id=3)
            label(p, 0, 2, .77, 3.)
            p.record_direct_evidence(np.array([1], np.uint32))
            raise RuntimeError("rollback")
    assert p._history is before and p.history_points == 2 and p.stamp == 2.
    np.testing.assert_array_equal(p.used_captures(), [1, 2])
    np.testing.assert_array_equal(p.semantic, [0])
    p.apply_pose_corrections({1: pose(-2.), 2: pose(-2.)})
    assert p.cells[:, 0].tolist() == [-2]


def test_rotations_signed_floor_and_hidden_sources_match_independent_union(pipeline):
    p = pipeline()
    rng = np.random.default_rng(9314)
    scans = [rng.uniform(-4., 4., (101 + i, 3)) for i in range(4)]
    scans[-1][::7] = np.nan
    poses = [pose() for _ in scans]
    for k, xyz in enumerate(scans):
        p.update(xyz, float(k), capture_id=k)
    for correction in ({1: pose(-3., -2., 33.), 3: pose(.4, .3, -72.)},
                       {0: pose(5., 2., 35.), 1: pose(1., 2., -20.)},
                       {3: pose(1048580., .4, 180.)}):
        p.apply_pose_corrections(correction)
        for k, delta in correction.items():
            poses[k] = delta @ poses[k]
        raw = [transform_world_points(xyz, t, use_native=False) for xyz, t in zip(scans, poses)]
        points = np.vstack(raw)
        cells = np.unique(np.floor(points[np.isfinite(points).all(axis=1)]).astype(np.int64), axis=0)
        np.testing.assert_array_equal(p.cells, cells)
        valid = p._input_map >= 0
        np.testing.assert_array_equal(valid, np.isfinite(scans[-1]).all(axis=1))
        np.testing.assert_array_equal(cells[p._input_map[valid]], np.floor(raw[-1][valid]))
        np.testing.assert_array_equal(p._input, raw[-1])


def test_ordinary_and_snapshot_modes_do_not_accumulate_unneeded_history():
    for mode in ("scan", "snapshot"):
        p = DenseCloudPipeline(DenseCloudConfig(input_mode=mode, max_history_points=1))
        p.update(np.ones((6, 3)), 1., capture_id=-1 if mode == "scan" else 5)
        assert p.history_points == 0
    with pytest.raises(ValueError, match="max_history_points"):
        DenseCloudConfig(max_history_points=0)


@pytest.mark.parametrize("invalid_rows", [0, 2])
def test_one_finite_row_on_a_boundary_matches_initial_transform(pipeline, invalid_rows):
    p = pipeline()
    # A one-row product may use GEMV while the batched kernel models GEMM.
    # On the boundary, a one-ulp difference can select the adjacent cell.
    xyz = np.full((1 + invalid_rows, 3), np.nan)
    xyz[-1] = [-3.005626986262695, 3.435439648379708, 3.6352683736028606]
    target = np.eye(4)
    target[:3, :3] = [
        [-.06314242435488199, .37823661030255973, -.9235529767552146],
        [-.4631861578654701, .8085906411849628, .362821937250099],
        [.8840088333316654, .4506864116155717, .12413758889501464]]
    target[:3, 3] = -(xyz[-1:] @ target[:3, :3].T)[0]
    expected = transform_world_points(xyz, target, use_native=False)
    p.update(xyz, 1., capture_id=1)
    label(p, 0, 2, .75, 1.)
    p.apply_pose_corrections({1: target})
    np.testing.assert_array_equal(p.points, expected[-1:])
    np.testing.assert_array_equal(p.cells, np.floor(expected[-1:]))
    np.testing.assert_array_equal(p._input_map, [-1] * invalid_rows + [0])
    p.apply_pose_corrections({1: pose(2.)})
    np.testing.assert_array_equal(p.semantic, [2])


@pytest.mark.parametrize("insert", [False, True])
def test_lengthening_ttl_does_not_restore_expired_measurements(pipeline, insert):
    from dataclasses import replace

    p = pipeline(label_ttl_sec=2.)
    p.update([[.2, 0, 1]], 1., capture_id=1)
    label(p, 0, 1, .9, 1.)
    p.update([[2.2, 0, 1]], 4., capture_id=2)
    label(p, 1, 2, .7, 4.)
    np.testing.assert_array_equal(p.semantic, [0, 2])
    p.config = replace(p.config, label_ttl_sec=0.)
    if insert:
        p.update(np.empty((0, 3)), 5., capture_id=3)
    p.apply_pose_corrections({1: pose(1.)})
    np.testing.assert_array_equal(p.semantic, [0, 2])


def test_chunked_projection_keeps_earliest_direct_tie_and_newest_unknown(monkeypatch):
    from semantic_mapping import scan_history

    monkeypatch.setattr(scan_history, "_BATCH_ROWS", 2)
    p = DenseCloudPipeline(DenseCloudConfig(
        input_mode="scan", native_kernels=False, voxel_size=1., min_region_voxels=1))
    p.labels.update({1: "road", 2: "tree"})
    for k in range(7):
        p.update([[k * 3 + .1, 0., 1.], [k * 3 + 1.2, 0., 1.]], 1., capture_id=k)
        label(p, 2 * k, 1 if k == 0 else 2, .7, 1.)
    p.apply_pose_corrections({k: pose(-k * 3.) for k in range(7)})
    np.testing.assert_array_equal(p.capture_ids, [0, 6])
    np.testing.assert_array_equal(p.semantic, [1, 0])
    np.testing.assert_array_equal(p._input_map, [0, 1])
