"""Cross-view semantic voting and map-coordinate object tracking."""
import numpy as np
import pytest

from semantic_mapping.geometry_utils import bbox3d_from_points
from semantic_mapping.map_boxes import MapBox, MapBoxTracker, merge_camera_boxes
from semantic_mapping.multi_camera import vote_labels


def test_camera_vote_has_consensus_and_ignores_unknown():
    labels = np.array([[4, 0, 1, 0], [4, 3, 2, 0], [2, 3, 0, 0]])
    weights = np.array([[.6, 1., .9, 1.], [.6, .8, .5, 1.], [.9, .3, 1., 1.]])
    chosen, scores, sources = vote_labels(labels, weights)
    np.testing.assert_array_equal(chosen, [4, 3, 1, 0])
    np.testing.assert_allclose(scores, [1.2, 1.1, .9, 0.])
    np.testing.assert_array_equal(sources, [3, 6, 1, 0])


def test_thermal_vote_does_not_override_two_rgb_views():
    ids = np.array([[0, 2], [1, -1], [1, 3]])
    weights = np.array([[1., .8], [1., 0.], [.25, .25]])
    result, _, _ = vote_labels(ids, weights, unknown=-1)
    np.testing.assert_array_equal(result, [1, 2])


def make_box(bounds, camera="left", track=1):
    return MapBox("car", .8, np.asarray(bounds, dtype=float), 20,
                  frozenset([(camera, track)]))


def test_map_box_is_independent_of_robot_heading():
    physical = np.array([[x, y, z] for x in [2., 5.] for y in [1., 2.] for z in [.2, 1.4]])
    pose = np.eye(4)
    angle = .8
    pose[:3, :3] = [[np.cos(angle), -np.sin(angle), 0.],
                    [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]]
    pose[:3, 3] = [1., 3., 0.]
    sensor = (physical - pose[:3, 3]) @ pose[:3, :3]
    corrected = sensor @ pose[:3, :3].T + pose[:3, 3]
    np.testing.assert_allclose(bbox3d_from_points(corrected), bbox3d_from_points(physical))
    tracker = MapBoxTracker()
    before = tracker.update(1., [make_box(bbox3d_from_points(physical))])[0]
    after = tracker.update(1.1, [make_box(bbox3d_from_points(corrected))])[0]
    assert before.track_id == after.track_id
    np.testing.assert_allclose(before.bounds, after.bounds)


def test_cross_camera_boxes_merge_but_not_two_objects_in_one_camera():
    a = make_box([0, 0, 0, 2, 1, 1])
    b = make_box([.1, 0, 0, 2.1, 1, 1], "right")
    c = make_box([.1, 0, 0, 2.1, 1, 1], "left", 2)
    merged = merge_camera_boxes([a,b,c])
    assert len(merged) == 2
    assert len(merged[0].camera_tracks) == 2
    assert len(merged[1].camera_tracks) == 1


def test_unsupported_boxes_are_removed():
    tracker = MapBoxTracker()
    assert tracker.update(1.,[make_box([0,0,0,1,1,1])])
    assert tracker.update(1.1,[]) == []


def test_persistent_camera_batch_preserves_unseen_and_older_evidence():
    from semantic_mapping.dense_cloud import DenseCloudConfig, DenseCloudPipeline, CameraLabels
    from semantic_mapping.types import Detection2D, CameraIntrinsics
    from semantic_mapping.multi_camera import annotate_cameras

    config = DenseCloudConfig(input_mode="scan",voxel_size=.1,allow_yoloe_labels=True,
                              ground_exclusion=False,mask_depth_gap=0.)
    pipeline = DenseCloudPipeline(config)
    intr = CameraIntrinsics(2.,2.,2.,2.,5,5)
    pose = np.eye(4)
    mask = np.ones((5,5),bool)

    def annotation(t,label):
        return CameraLabels(t,intr,pose,[Detection2D(np.array([0,0,5,5]),label,.9,mask)],source="yoloe")
    pipeline.update(np.array([[0.,0.,2.]]),1.,pose,return_result=False)
    annotate_cameras(pipeline,[(annotation(1.,"gravel"),1.)],preserve_previous=True)
    gravel = next(i for i,v in pipeline.labels.items() if v == "gravel")
    assert pipeline.semantic[0] == gravel
    pipeline.update(np.array([[1.,0.,2.]]),1.1,pose,return_result=False)
    annotate_cameras(pipeline,[(annotation(1.1,"grass"),1.)],preserve_previous=True)
    grass = next(i for i,v in pipeline.labels.items() if v == "grass")
    np.testing.assert_array_equal(pipeline.semantic,[gravel,grass])
    # An older image may still be geometrically usable, but cannot overwrite
    # newer evidence. Geometry-only updates must also retain both labels.
    annotate_cameras(pipeline,[(annotation(1.05,"gravel"),1.)],preserve_previous=True)
    np.testing.assert_array_equal(pipeline.semantic,[gravel,grass])
    pipeline.update(np.array([[2.,0.,2.]]),1.2,pose,return_result=False)
    annotate_cameras(pipeline,[],preserve_previous=True)
    np.testing.assert_array_equal(pipeline.semantic,[gravel,grass,0])


def test_compact_persistent_batch_preserves_full_vote_and_history(monkeypatch):
    from semantic_mapping import native
    from semantic_mapping.dense_cloud import DenseCloudConfig, DenseCloudPipeline, CameraLabels
    from semantic_mapping.types import Detection2D, CameraIntrinsics
    from semantic_mapping.multi_camera import annotate_cameras

    cfg = DenseCloudConfig(input_mode="scan", voxel_size=.1, ground_exclusion=False,
                           mask_depth_gap=0., min_region_voxels=1, allow_yoloe_labels=True)
    intr = CameraIntrinsics(10.,10.,10.,10.,21,21)
    left = np.zeros((21,21),bool); left[:,:11] = True
    right = ~left

    def cam(t, label, mask, score):
        return CameraLabels(t,intr,np.eye(4),[
            Detection2D(np.array([0,0,21,21]),label,score,mask)],source="yoloe")

    def run(compact):
        monkeypatch.setattr(native,"sparse_dense_evidence",compact)
        p = DenseCloudPipeline(cfg)
        p.update(np.array([[x,0.,2.] for x in np.linspace(-1,1,40)]),1.)
        p.annotate(cam(1.,"old",np.ones((21,21),bool),.9))
        p.update(np.array([[-.6,0.,2.],[.6,0.,2.],[0.,0.,2.]]),1.1)
        # Older annotation, competing labels, agreement and invisible history.
        cameras = [(cam(1.05,"other",left,.8),.8),(cam(1.12,"new",right,.7),1.),
                 (cam(1.1,"new",right,.8),.6)]
        _,sources = annotate_cameras(p,cameras,preserve_previous=True,return_evidence=False)
        return p,sources
    ref,r = run(False); actual,s = run(True)
    for name in ("semantic","confidence","label_stamp","_visible"):
        np.testing.assert_array_equal(getattr(ref,name),getattr(actual,name))
    np.testing.assert_array_equal(r,s)
    assert ref.labels == actual.labels and ref._last_camera == actual._last_camera


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("preserve,return_evidence", [(True, False), (True, True), (False, True)])
def test_only_positive_votes_refresh_timestamp(monkeypatch, compact, preserve, return_evidence):
    from semantic_mapping import native
    from semantic_mapping.dense_cloud import DenseCloudConfig, DenseCloudPipeline, CameraLabels
    from semantic_mapping.types import Detection2D, CameraIntrinsics
    from semantic_mapping.multi_camera import annotate_cameras

    monkeypatch.setattr(native, "sparse_dense_evidence", compact)
    p = DenseCloudPipeline(DenseCloudConfig(voxel_size=.1, ground_exclusion=False, min_camera_score=0.,
                                             mask_depth_gap=0., input_mode="scan"))
    p.update(np.array([[0., 0., 2.]]), 1.)
    intr = CameraIntrinsics(2., 2., 2., 2., 5, 5)

    def camera(stamp, score):
        detection = Detection2D(np.array([0, 0, 5, 5]), "crate", score, np.ones((5, 5), bool))
        return CameraLabels(stamp, intr, np.eye(4), [detection])

    original = p.semantic, p.confidence, p.label_stamp
    evidence, bits = annotate_cameras(p, [(camera(1., .75), 1.), (camera(1.09, 0.), 1.)],
                                      preserve_previous=preserve, return_evidence=return_evidence)
    assert p.label_stamp[0] == 1. and p.confidence[0] == .75 and bits[0] == 1
    assert all(a is b for a, b in zip(original, (p.semantic, p.confidence, p.label_stamp)))
    if return_evidence:
        assert [e.stamp for e in evidence] == [1., 1.09]
        assert [e.confidence[0] for e in evidence] == [.75, 0.]
        assert all(e.pixel_projection is not None and e.visible[0] for e in evidence)
        assert all(not np.shares_memory(e.semantic, p.semantic) for e in evidence)


def test_native_compact_vote_matches_independent_camera_order_oracle():
    from semantic_mapping import native
    k = native.annotation_kernels
    if not hasattr(k, "fuse_camera_evidence"):
        pytest.skip("native camera fusion unavailable")
    rng = np.random.default_rng(105)
    for views in (0, 1, 2, 3, 4, 32):
        n = 111
        prior = rng.integers(0, 5, size=n).astype(float)
        rows = []
        votes = [{} for _ in range(n)]
        for i in range(views):
            indices = np.flatnonzero(rng.random(n) < .65)
            labels = rng.integers(1, 6, size=len(indices), dtype=np.int32)
            scores = rng.integers(0, 5, size=len(indices)).astype(np.float32)/4
            stamp = float(i % 4)
            weight = .5 if i % 3 else 1.
            rows.append((indices, labels, scores, stamp, weight))
            for j, label, score in zip(indices, labels, scores):
                if score > 0:
                    group = votes[j].setdefault(label, [0., 0., -np.inf, 0])
                    group[0] += float(score)*weight
                    group[1] = max(group[1], score)
                    group[2] = max(group[2], stamp)
                    group[3] |= 1 << i
        expected = []
        for j, groups in enumerate(votes):
            if groups:
                label = max(groups, key=lambda key: groups[key][0])
                _, score, stamp, sources = groups[label]
                if stamp >= prior[j]:
                    expected.append((j, label, score, stamp, sources))
        result = k.fuse_camera_evidence(rows, n, prior)
        assert list(zip(*result)) == expected
    for indices in ([1, 1], [1, 0], [-1, 1], [0, n]):
        with pytest.raises(ValueError):
            k.fuse_camera_evidence([(indices, [1, 2], [.5, 1.], 1., 1.)], n)
