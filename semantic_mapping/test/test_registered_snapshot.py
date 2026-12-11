import numpy as np
from semantic_mapping.dense_cloud import DenseCloudConfig
from semantic_mapping.registered_snapshot import RegisteredSnapshot
from semantic_mapping.types import CameraIntrinsics, Detection2D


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
