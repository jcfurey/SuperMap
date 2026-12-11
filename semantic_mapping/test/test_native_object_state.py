"""Native point-record ownership, transaction and numerical policy parity."""
import copy
import gc as py_gc
import pickle

import numpy as np
import pytest

from semantic_mapping import geometric_consistency as gc, native, object_records, semantic_fusion as sf
from semantic_mapping.object_map import ObjectMap, _OCCUPANCY_STEPS, _MEMBERSHIP_STEPS
from semantic_mapping.types import ObjectStatus

K = native.kernels
pytestmark = pytest.mark.skipif(not hasattr(K, "ObjectRecordState"), reason="native record state unavailable")
Record = getattr(K, "ObjectRecordState", None)


def make_records(n, support=True, captures=True):
    rng = np.random.default_rng(743)
    points = rng.uniform(-3., 3., (n, 3))
    odds = rng.uniform(-9., 9., n)
    member = rng.uniform(-9., 9., n)
    counts = rng.uniform(-2., 8., n) if support else np.empty(0)
    anchors = rng.integers(-1, 50, n, dtype=np.int64) if captures else np.empty(0, dtype=np.int64)
    return points, odds, member, counts, anchors


def assert_records(actual, expected):
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
        assert a.dtype == b.dtype


@pytest.mark.parametrize("support", [False, True])
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("preserve", [False, True])
@pytest.mark.parametrize("membership", [False, True])
def test_evidence_fused_pruning_matches_reference(support, capture, preserve, membership):
    rng = np.random.default_rng(96)
    n = 487
    arrays = make_records(n, support, capture)
    points, odds, member, counts, anchors = arrays
    state = Record.adopt(*arrays)
    states = rng.integers(0, 4, n, dtype=np.int64)
    pixels = rng.integers(-1, 10, (n, 2), dtype=np.int64)
    inside = rng.random(n) > .6 if membership else None
    expected_odds = gc.update_log_odds(odds, gc.inverse_sensor_model(states))
    expected_membership = sf.update_point_membership(member, states == gc.GeometricState.OBSERVABLE, inside) \
        if membership else member
    cutoff, membership_cutoff = -3.5, -2.
    contradicted = expected_odds < cutoff
    keep = ~(contradicted | (expected_membership < membership_cutoff))
    new, confirmed, gone, unread, contradiction_count, removed = state.evidence(
        states, pixels, inside, *_OCCUPANCY_STEPS, gc.LOG_ODDS_MIN, gc.LOG_ODDS_MAX,
        *_MEMBERSHIP_STEPS, 8., cutoff, membership_cutoff, preserve, support)
    assert confirmed == np.count_nonzero(states == 0)
    assert gone == np.count_nonzero(states == 2)
    assert unread == np.count_nonzero((states == 3) & (pixels[:, 0] >= 0))
    assert contradiction_count == contradicted.sum()
    if preserve:
        assert removed == 0
        expected = points, expected_odds, expected_membership, counts, anchors
        assert new.shares(state)[0] and new.shares(state)[4]
    else:
        assert removed == np.count_nonzero(~keep)
        expected = (points[keep], expected_odds[keep], expected_membership[keep],
                    counts[keep] if support else counts,
                    (anchors if capture else np.full(n, -1, np.int64))[keep])
    assert_records(new.arrays(), expected)
    assert_records(state.arrays(), arrays)  # no mutation of input generation


@pytest.mark.parametrize("support", [False, True])
@pytest.mark.parametrize("miss", [0., .37])
def test_measured_support_transaction(support, miss):
    points, odds, member, counts, anchors = make_records(199, support)
    state = Record.adopt(points, odds, member, counts, anchors)
    rng = np.random.default_rng(11)
    hit = rng.random(len(points)) > .4
    seen = rng.random(len(points)) > .3
    expected = (counts if support else np.ones(len(points))) + hit
    if miss:
        expected -= miss * (seen & ~hit)
    expected = np.minimum(expected, 5.)
    keep = expected > .9 if miss else np.ones(len(points), bool)
    result, removed = state.reinforce(hit, seen, miss, 5., .9)
    assert removed == np.count_nonzero(~keep)
    assert_records(result.arrays(), (points[keep], odds[keep], member[keep], expected[keep], anchors[keep]))


def test_native_view_lifetimes_and_malformed_transaction():
    arrays = make_records(37)
    state = Record.adopt(*arrays)
    prior = state.arrays()
    # Adoption copies caller memory. Mutations of native views remain visible,
    # but a new allocation never rewrites an already retained generation.
    arrays[0][:] = 0.
    assert np.any(prior[0])
    prior[1][0] = 17.
    assert state.arrays()[1][0] == 17.
    with pytest.raises(ValueError):
        state.subset(np.array([1, 38]), True)
    with pytest.raises(ValueError):
        state.replace_points(np.zeros((38, 3)))
    with pytest.raises(ValueError):
        Record.adopt(prior[0], prior[1][:-1], *prior[2:])
    selected = state.subset(np.array([4, 2, 4, 0]), True)
    assert selected.size == 4
    assert_records(selected.arrays(), tuple(a[[4, 2, 4, 0]] for a in prior))
    del state, selected
    py_gc.collect()
    assert prior[1][0] == 17. and prior[0].shape == (37, 3)


def test_prepared_geometry_identity_and_legacy_replacement(monkeypatch):
    monkeypatch.setattr(native, "object_record_kernels", K)
    m = ObjectMap(min_geometry_voxels=1, bbox_min_support=2, voxel_size=.1)
    m.capture_id = 15
    obj = m.spawn(np.array([0., 0., 20., 20.]), np.array([[0., 0., 2.], [.2, .2, 2.]]), "car", .9, 1.)
    old_points = obj.points_world
    old_odds = obj.point_log_odds
    calibration = np.array([[10., 0., 10.], [0., 10., 10.], [0., 0., 1.]])
    pose, depth = np.eye(4), np.full((20, 20), 2.)
    m.prepare_evidence([obj], calibration, pose, depth)
    prepared = m._prepared_classification(obj, calibration, pose, depth)
    assert prepared is not None
    m._apply_evidence(obj, calibration, pose, depth, in_view=True)
    assert obj.points_world is old_points and obj.point_log_odds is not old_odds
    assert np.all(old_odds == 0) and np.all(obj.point_log_odds > 0)
    assert m._prepared_classification(obj, calibration, pose, depth) is not None
    # Direct field assignment invalidates the owner; no stale buffer may be
    # used in a subsequent fuse. The legacy path re-adopts aligned records.
    obj.point_capture = np.array([101, 102], dtype=np.int64)
    assert object_records.current(obj) is None
    m.capture_id = 103
    m._fuse_points(obj, np.array([[.5, .5, 2.]]))
    np.testing.assert_array_equal(obj.point_capture, [101, 102, 103])
    assert object_records.current(obj) is not None
    assert m._prepared_classification(obj, calibration, pose, depth) is None
    # Copy/pickle retain public Python state, not a native pointer.
    for copied in (copy.deepcopy(obj), pickle.loads(pickle.dumps(obj))):
        assert_records(object_records.arrays(obj), object_records.arrays(copied))
        assert object_records.current(copied) is None
        copied.points_world[:] = 0.
        assert np.any(obj.points_world)


@pytest.mark.parametrize("track_support", [False, True])
def test_native_merge_cap_and_clear_equal_reference(monkeypatch, track_support):
    def run(kernels):
        monkeypatch.setattr(native, "object_record_kernels", kernels)
        m = ObjectMap(voxel_size=.1, min_geometry_voxels=1, max_points_per_object=37,
                      bbox_min_support=2 if track_support else 1)
        m.capture_id = 41
        old = np.column_stack([np.arange(50)*.2, np.zeros(50), np.ones(50)])
        keep = m.spawn(np.array([0.,0.,10.,10.]), old, "fence", .9, 1.)
        m.capture_id = 42
        new = np.vstack([old[:20]+[.01,0.,0.], np.column_stack([np.arange(50,80)*.2,np.zeros(30),np.ones(30)])])
        drop = m.spawn(np.array([0.,0.,10.,10.]), new, "fence", .9, 2.)
        keep.point_log_odds[::3] = .8
        drop.point_membership[::4] = .6
        if track_support:
            drop.point_support[:20] = 5.
            keep.point_support[::7] = 6.
        m._merge_into(keep, drop)
        assert len(keep.points_world) == 37 and list(m.objects) == [1]
        merged = tuple(a.copy() for a in object_records.arrays(keep))
        bbox = keep.bbox3d.copy()
        keep.status = ObjectStatus.DISAPPEARED
        m.compact_disappeared(grace_period_frames=0)
        assert len(keep.points_world) == 0
        assert_records(object_records.arrays(keep), (np.zeros((0,3)), np.zeros(0), np.zeros(0),
                                                    np.zeros(0), np.zeros(0, np.int64)))
        np.testing.assert_array_equal(keep.bbox3d, bbox)
        if kernels is not None:
            assert object_records.current(keep) is not None
        return merged, bbox
    a,abox = run(None);b,bbox = run(K)
    assert_records(a,b)
    np.testing.assert_array_equal(abox,bbox)


def test_replacement_and_clear_provenance_share_only_unchanged_records():
    arrays = make_records(20)
    state = Record.adopt(*arrays)
    original = state.arrays()
    corrected = state.replace_points(arrays[0] + [1.,2.,3.])
    assert corrected.shares(state) == (False, True, True, True, True)
    cleared = corrected.clear_captures()
    assert cleared.shares(corrected) == (True, True, True, True, False)
    assert_records(cleared.arrays(), (arrays[0]+[1.,2.,3.], *arrays[1:4], np.empty(0,np.int64)))
    assert_records(state.arrays(), arrays)
    assert_records(original, arrays)


def test_sparse_candidate_pairs_match_dense_geometry(monkeypatch):
    from semantic_mapping import association
    rng = np.random.default_rng(57)
    no, nd = 83, 45
    low = rng.normal(size=(no, 3))
    boxes = np.column_stack([low, low + rng.uniform(.1, 1.5, (no, 3))])
    low = rng.normal(size=(nd, 3))
    detections = np.column_stack([low, low + rng.uniform(.1, 1.5, (nd, 3))])
    obj_labels = [rng.choice(9, 3, replace=True).tolist() if i % 4 else [] for i in range(no)]
    det_labels = rng.integers(-1, 9, nd, dtype=np.int64)
    offsets = np.r_[0, np.cumsum([len(a) for a in obj_labels])].astype(np.int64)
    labels = np.array([code for a in obj_labels for code in a], np.int64)
    compatible = np.array([[label >= 0 and label in a for label in det_labels] for a in obj_labels])
    overlap, admissible = K.object_3d_candidates(boxes, detections, compatible, .05, .2)
    rows, cols, values = K.object_3d_candidate_pairs(boxes, detections, offsets, labels, det_labels, .05, .2)
    rr, cc = np.nonzero(admissible)
    assert_records((rows, cols, values), (rr, cc, overlap[rr, cc]))
    wrong = offsets.copy()
    wrong[2] = -1
    with pytest.raises(ValueError):
        K.object_3d_candidate_pairs(boxes, detections, wrong, labels, det_labels, .05, .2)
    # Full assignment including repeated labels, low belief mass, empty
    # geometry, absent lifts, noncanonical caller index order and ties.
    m = ObjectMap(min_geometry_voxels=1)
    objs = [m.spawn(np.array([0.,0.,10.,10.]), np.array([[0.,0.,2.],[.5,.5,2.5]])+i*.01,
                    "car",.9,float(i)) for i in range(9)]
    objs[1].label_belief = {"car":.03,"truck":.97}
    objs[4].points_world = np.zeros((0,3))
    det_boxes = [objs[i].bbox3d.copy() if i % 3 else None for i in range(9)]
    det_labels = ["truck" if i % 2 else "car" for i in range(9)]
    results = []
    for backend in (None,K):
        monkeypatch.setattr(native,"object_record_kernels",backend)
        results.append(association.associate_3d(det_boxes,det_labels,objs,
            candidate_objects=[8,6,4,2,0,1,3,5,7],candidate_detections=[8,4,7,2,0,1,3,5,6]))
    assert results[0] == results[1]


def test_graph_correction_stages_all_record_updates_before_commit(monkeypatch):
    from semantic_mapping.pipeline import PipelineConfig, SemanticMappingPipeline
    monkeypatch.setattr(native, "object_record_kernels", K)
    p = SemanticMappingPipeline(PipelineConfig(voxel_size=.05, ground_exclusion=False, min_geometry_voxels=1))
    m = p.object_map
    objects = []
    for i in range(2):
        m.capture_id = 10+i
        objects.append(m.spawn(np.array([0.,0.,10.,10.]),
            np.array([[.1+i,0.,2.],[.3+i,0.,2.]]),"chair",.9,float(i)))
    previous = [(obj._record_state, object_records.arrays(obj), obj.bbox3d.copy()) for obj in objects]
    delta = np.eye(4)
    delta[0,3] = 5.
    stage = object_records.stage_points

    def fail_second(obj, points):
        if obj is objects[1]:
            raise RuntimeError("injected allocation failure")
        return stage(obj, points)

    monkeypatch.setattr(object_records, "stage_points", fail_second)
    with pytest.raises(RuntimeError):
        p.apply_pose_corrections({10:delta, 11:delta})
    for obj, (state, views, box) in zip(objects, previous):
        assert obj._record_state is state
        assert all(a is b for a,b in zip(object_records.arrays(obj),views))
        np.testing.assert_array_equal(obj.bbox3d,box)
    monkeypatch.setattr(object_records,"stage_points",stage)
    assert p.apply_pose_corrections({10:delta, 11:delta})
    for obj, (_, views, _) in zip(objects, previous):
        np.testing.assert_array_equal(obj.points_world, views[0]+[5.,0.,0.])
        assert all(a is b for a,b in zip(object_records.arrays(obj)[1:],views[1:]))
    p.clear_pose_provenance()
    for obj in objects:
        assert len(obj.point_capture) == 0 and object_records.current(obj) is not None


def test_native_state_map_serialization_remains_backend_independent(monkeypatch, tmp_path):
    from semantic_mapping import persistence
    monkeypatch.setattr(native, "object_record_kernels", K)
    source = ObjectMap(min_geometry_voxels=1, bbox_min_support=2, voxel_size=.1)
    source.capture_id = 72
    obj = source.spawn(np.array([0.,0.,10.,10.]), np.array([[0.,0.,2.],[.3,0.,2.]]), "chair", .9, 1.)
    obj.point_log_odds[:] = [1.,-1.]
    obj.point_membership[:] = [.5,-.5]
    obj.point_support[:] = [3.,2.]
    persistence.save_map(source, tmp_path/"native")
    reference = ObjectMap(min_geometry_voxels=1, bbox_min_support=2, voxel_size=.1)
    monkeypatch.setattr(native,"object_record_kernels",None)
    persistence.load_map(tmp_path/"native",reference,resume=False)
    assert object_records.current(reference.objects[1]) is None
    assert_records(object_records.arrays(reference.objects[1]),object_records.arrays(obj))
    object_records.clear_captures(reference.objects[1])
    persistence.save_map(reference,tmp_path/"reference")
    monkeypatch.setattr(native,"object_record_kernels",K)
    restored = ObjectMap(min_geometry_voxels=1,bbox_min_support=2,voxel_size=.1)
    persistence.load_map(tmp_path/"reference",restored,resume=False)
    loaded = restored.objects[1]
    assert object_records.current(loaded) is not None
    assert len(loaded.point_capture) == 0
    assert_records(object_records.arrays(loaded),object_records.arrays(reference.objects[1]))
