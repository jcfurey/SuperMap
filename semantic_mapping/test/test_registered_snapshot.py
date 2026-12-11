import numpy as np
import pytest

from semantic_mapping.dense_cloud import DenseCloudConfig, DenseCloudPipeline
from semantic_mapping.registered_snapshot import RegisteredSnapshot
from semantic_mapping.types import CameraIntrinsics, Detection2D


@pytest.mark.parametrize("enabled", [True, False])
def test_registered_snapshot_uses_absolute_deadline_and_preserves_current_hits(enabled):
    cfg = DenseCloudConfig(voxel_size=.1, min_region_voxels=1, native_kernels=enabled)
    history = RegisteredSnapshot(cfg, ttl_s=.1)
    pose = np.eye(4)
    xyz = np.array([[0., 0., 1.], [2., 0., 1.]])
    first = history.prepare(xyz, 1., pose, pose)
    first.labels[1] = "road"
    first.semantic[:] = 1
    first.confidence[:] = .9
    first.label_stamp[:] = 1.
    history.reconcile(first, pose, pose)
    second = history.prepare(xyz, 1.1, pose, pose)
    second.labels[2**31-1] = "tree"
    second.semantic[1] = 2**31-1
    second.confidence[1] = .4
    second.label_stamp[1] = 1.1
    result = history.reconcile(second, pose, pose)
    assert result.labels == {0: "unknown", 1: "road", 2: "tree"}
    np.testing.assert_array_equal(result.semantic_ids, [1, 2])
    np.testing.assert_array_equal(second.label_stamp, [1., 1.1])
    third = history.prepare(xyz, np.nextafter(1.1, 2.), pose, pose)
    np.testing.assert_array_equal(history.reconcile(third, pose, pose).semantic_ids, [0, 2])


@pytest.mark.parametrize("enabled", [True, False])
def test_reconciliation_failure_preserves_incoming_frame_and_history(monkeypatch, enabled):
    cfg = DenseCloudConfig(max_labels=2, min_region_voxels=1, native_kernels=enabled)
    history = RegisteredSnapshot(cfg, ttl_s=.2)
    pose = np.eye(4)
    xyz = np.array([[0., 0., 1.]])
    history.reconcile(history.prepare(xyz, 1., pose, pose), pose, pose)
    saved = history.previous
    pose[0, 3] = .01
    assert history.previous_pose[0, 3] == 0.
    scan = history.prepare(xyz, 1.1, pose, pose)
    scan.labels.update({1: "road", 2: "tree"})
    with pytest.raises(ValueError, match="capacity"):
        history.reconcile(scan, pose, pose)
    assert history.labels == {0: "unknown"} and history.previous is saved
    del scan.labels[2]
    before = vars(scan).copy()
    with monkeypatch.context() as fail:
        def fail_output(self):
            raise RuntimeError("publication failed")
        fail.setattr(DenseCloudPipeline, "result", fail_output)
        with pytest.raises(RuntimeError, match="publication failed"):
            history.reconcile(scan, pose, pose)
    assert all(vars(scan)[name] is value for name, value in before.items())
    assert history.previous is saved and history.previous_stamp == 1.
    assert history.labels == {0: "unknown"}
    history.reconcile(scan, pose, pose)
    assert history.labels[1] == "road"


def test_registered_isolated_voxels_reconcile_one_based_region_ids():
    for enabled in (True, False):
        cfg = DenseCloudConfig(voxel_size=.1, neighbor_radius=.2, min_region_voxels=1, native_kernels=enabled)
        for n in (1, 5):
            history = RegisteredSnapshot(cfg)
            pose = np.eye(4)
            xyz = np.column_stack((np.arange(n), np.zeros(n), np.ones(n)))
            for stamp in (1., 1.1):
                pipeline = history.prepare(xyz, stamp, pose, pose)
                history.reconcile(pipeline, pose, pose)
                np.testing.assert_array_equal(pipeline.regions, np.arange(1, n+1))
                assert pipeline._next_region == n+1
            result, counter = pipeline._stable_regions(
                np.array([2**31-1, -1, 9, 9], np.int32), np.array([5, -1, 5, -1], np.int32))
            np.testing.assert_array_equal(result, [n+1, -1, 5, 5])
            assert counter == n+2


def test_registered_history_retains_only_current_voxels_until_ttl():
    cfg = DenseCloudConfig(voxel_size=.1,neighbor_radius=.3,normal_radius=.4,
        min_region_voxels=1,allow_yoloe_labels=True,min_camera_score=.1,
        camera_splat_radius=0.,ground_exclusion=False,workers=1)
    history = RegisteredSnapshot(cfg,ttl_s=.4)
    intr = CameraIntrinsics(20.,20.,24.,24.,48,48)
    pts = np.array([[.02,.02,2.02],[.22,.02,2.02],[.02,.22,2.02]])
    pose = np.eye(4)
    det = Detection2D(np.array([0.,0.,48.,48.]),"terrain",.8,np.ones((48,48),bool))
    first = history.update(pts,1.,intr,1.,np.eye(4),[det],pose,pose)
    assert (first.semantic_ids > 0).sum() == 3
    moved = pose.copy();moved[0,3] = .4
    # Two old cells are still observed, plus one previously unseen cell.
    now_world = np.vstack([pts[:2], [1.02,.02,2.02]])
    now_sensor = now_world-moved[:3,3]
    result = history.update(now_sensor,1.1,intr,1.1,np.eye(4),[],moved,moved)
    assert len(result.points_world) == 3
    assert (result.semantic_ids > 0).sum() == 2
    assert result.semantic_ids[-1] == 0 and result.stats["retained_camera_voxels"] == 2
    np.testing.assert_allclose(result.points_world,now_world)
    expired = history.update(now_sensor,1.5,intr,1.5,np.eye(4),[],moved,moved)
    assert not expired.semantic_ids.any()
    unregistered = history.update(now_sensor,1.6,intr,1.6,np.eye(4),[])
    assert not unregistered.semantic_ids.any() and not unregistered.stats["registered_snapshot"]
