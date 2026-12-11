import numpy as np

from semantic_mapping import native
from semantic_mapping.object_map import ObjectMap, voxel_downsample
from semantic_mapping.types import ObjectStatus


def test_voxel_downsample_deduplicates_nearby_points():
    points = np.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [1.0, 1.0, 1.0]])
    downsampled = voxel_downsample(points, voxel_size=0.05)
    assert downsampled.shape[0] == 2


def test_occupancy_thresholds_include_points_already_pruned(monkeypatch):
    # Reconstructing the occupied count as (occupied/alive)*alive gives
    # 7.000000000000001 and 50.99999999999999 in these two cases.
    for backend in (native.object_record_kernels, None):
        monkeypatch.setattr(native, "object_record_kernels", backend)
        for occupied, alive, contradicted, expected in [(7, 25, 10, ObjectStatus.DISAPPEARED),
                                                        (51, 84, 1, ObjectStatus.ACTIVE)]:
            m = ObjectMap()
            points = np.column_stack((np.arange(alive) * .25, np.zeros(alive), np.ones(alive)))
            obj = m.spawn(np.array([0., 0., 1., 1.]), points, "chair", .9, 0.)
            obj.status = ObjectStatus.ACTIVE
            obj.points_contradicted = contradicted
            obj.point_log_odds[:occupied] = 0.
            obj.point_log_odds[occupied:] = -1.
            monkeypatch.setattr(m, "_apply_evidence", lambda *a, **kw: (5, 0, 0))
            m.update_unmatched(obj, np.eye(3), np.eye(4), np.ones((2, 2)), in_view=True)
            assert obj.status == expected


def test_evidence_share_at_a_decimal_threshold_counts_the_frame():
    m = ObjectMap(disappeared_occupied_fraction=.58, active_occupied_fraction=.8)
    obj = m.spawn(np.zeros(4), np.array([[0., 0., 1.]]), "chair", .9, 0.)
    # .58 * 100 rounds down, but precisely 58% of the points were confirmed.
    m._count_seen_through(obj, 58, 42, 0, np.eye(3), np.eye(4), None)
    assert obj.seen_through_frames == 1


def test_spawn_creates_tentative_instance():
    m = ObjectMap()
    points = np.array([[0.0, 0.0, 1.0], [0.1, 0.1, 1.0]])
    obj = m.spawn(np.array([0.0, 0.0, 10.0, 10.0]), points, "chair", 0.9, stamp=0.0)
    assert obj.status == ObjectStatus.TENTATIVE
    assert obj.label == "chair"
    assert 1 in m.objects


def test_merging_dynamic_duplicates_keeps_newest_geometry_and_oldest_id():
    m = ObjectMap(dynamic_geometry_labels=['person'])
    box = np.array([0., 0., 10., 10.])
    old = m.spawn(box, np.array([[0., 0., 2.], [.1, .1, 2.]]), 'person', .9, 1.)
    new = m.spawn(box, np.array([[0., 0., 2.1], [.1, .1, 2.1]]), 'person', .9, 2.)
    new.point_log_odds[:] = 2.
    expected = new.points_world.copy()
    assert m.merge_duplicates(distance_threshold=.25) == [(old.instance_id, new.instance_id)]
    np.testing.assert_array_equal(old.points_world, expected)
    np.testing.assert_array_equal(old.point_log_odds, np.full(len(expected), 2.))
    assert old.latest_stamp == 2. and old.first_seen_stamp == 1. and old.hits == 2


def _identity_camera_looking_at_z():
    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    T_world_from_cam = np.eye(4)
    depth = np.full((80, 100), 2.0)
    return K, T_world_from_cam, depth


def test_confirm_tentative_promotes_after_enough_hits():
    m = ObjectMap(min_observations_for_confidence_check=100)
    points = np.array([[0.0, 0.0, 2.0]])
    obj = m.spawn(np.array([40.0, 30.0, 60.0, 50.0]), points, "chair", 0.95, stamp=0.0)
    obj.hits = 2
    m.confirm_tentative(obj, min_hits=2)
    assert obj.status == ObjectStatus.ACTIVE


def test_confirm_tentative_discards_low_confidence_after_enough_observations():
    m = ObjectMap(min_label_confidence=0.9, min_observations_for_confidence_check=3)
    points = np.array([[0.0, 0.0, 2.0]])
    obj = m.spawn(np.array([40.0, 30.0, 60.0, 50.0]), points, "chair", 0.2, stamp=0.0)
    obj.label_belief = {"chair": 0.5, "stool": 0.3, "bench": 0.2}  # never settled on a label
    obj.hits = 5
    m.confirm_tentative(obj, min_hits=1)
    assert obj.status == ObjectStatus.DISAPPEARED


def test_update_unmatched_marks_disappeared_when_evidence_contradicts():
    m = ObjectMap(tau_eps=0.1, disappeared_occupied_fraction=0.2)
    K, T, _ = _identity_camera_looking_at_z()
    points = np.array([[0.0, 0.0, 2.0]])
    obj = m.spawn(np.array([40.0, 30.0, 60.0, 50.0]), points, "chair", 0.9, stamp=0.0)
    obj.point_log_odds = np.array([1.0])  # a single prior confirmation

    # A new depth reading much farther away means "nothing there anymore". The
    # log-odds filter should require sustained contradicting evidence (not a
    # single frame) before flipping a previously-confirmed point to disappeared.
    contradicting_depth = np.full((80, 100), 6.0)
    for _ in range(5):
        m.update_unmatched(obj, K, T, contradicting_depth)
    assert obj.status == ObjectStatus.DISAPPEARED


def test_update_unmatched_stays_active_when_still_geometrically_consistent():
    m = ObjectMap(tau_eps=0.1, active_occupied_fraction=0.5)
    K, T, depth = _identity_camera_looking_at_z()
    points = np.array([[0.0, 0.0, 2.0]])
    obj = m.spawn(np.array([40.0, 30.0, 60.0, 50.0]), points, "chair", 0.9, stamp=0.0)
    obj.point_log_odds = np.array([3.0])

    m.update_unmatched(obj, K, T, depth)  # depth still matches the point
    assert obj.status != ObjectStatus.DISAPPEARED


def test_compact_disappeared_keeps_identity_releases_points_and_evicts_oldest():
    m = ObjectMap()
    points = np.random.default_rng(0).uniform(size=(30, 3))
    gone = [m.spawn(np.array([0, 0, 10, 10.0]), points + i, "box", 0.9, stamp=float(i)) for i in range(3)]
    for obj in gone:
        obj.status = ObjectStatus.DISAPPEARED
    alive = m.spawn(np.array([0, 0, 10, 10.0]), points + 10, "box", 0.9, stamp=9.0)
    alive.status = ObjectStatus.ACTIVE

    for _ in range(5):
        assert m.compact_disappeared(grace_period_frames=10, max_retired=10) == []
    assert all(o.points_world.shape[0] == 30 for o in gone)          # within the grace period: geometry kept
    for _ in range(6):
        m.compact_disappeared(grace_period_frames=10, max_retired=10)
    assert all(o.points_world.shape[0] == 0 and o.instance_id in m.objects for o in gone)
    assert all(np.all(o.bbox3d[3:] > o.bbox3d[:3]) for o in gone)     # last box survives for re-identification
    assert alive.points_world.shape[0] == 30 and alive.frames_since_seen == 0

    evicted = m.compact_disappeared(grace_period_frames=10, max_retired=1)
    assert evicted == [gone[0].instance_id, gone[1].instance_id]     # least recently seen go first
    assert set(m.objects) == {gone[2].instance_id, alive.instance_id}
    assert m._next_id == 5                                            # evicted IDs are never reused


def test_voxel_downsample_indices_keeps_first_occurrence_ascending():
    from semantic_mapping.object_map import voxel_downsample_indices

    points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.001, 0.0, 0.0]])
    keep = voxel_downsample_indices(points, voxel_size=0.05)
    assert keep.tolist() == [0, 1]


def test_fuse_points_keeps_log_odds_aligned_with_points():
    m = ObjectMap(voxel_size=0.05)
    obj = m.spawn(np.array([0.0, 0.0, 10.0, 10.0]), np.array([[0.0, 0.0, 1.0]]), "chair", 0.9, stamp=0.0)
    obj.point_log_odds[:] = 4.0  # the existing point has accumulated evidence
    m._fuse_points(obj, np.array([[0.001, 0.0, 1.0], [2.0, 2.0, 2.0]]))  # one duplicate voxel, one new
    assert obj.points_world.shape[0] == 2
    assert obj.point_log_odds.tolist() == [4.0, 0.0]  # existing evidence kept, new point neutral


def test_merge_duplicates_keeps_older_id_and_unions_points():
    m = ObjectMap()
    older = m.spawn(np.array([0.0, 0.0, 10.0, 10.0]), np.array([[0.0, 0.0, 1.0], [0.5, 0.5, 1.5]]), "chair", 0.9, 0.0)
    newer = m.spawn(np.array([0.0, 0.0, 10.0, 10.0]), np.array([[0.1, 0.1, 1.0], [0.6, 0.6, 1.6]]), "chair", 0.9, 0.1)
    older.status = ObjectStatus.OCCLUDED
    newer.status = ObjectStatus.ACTIVE
    merged = m.merge_duplicates(iou_threshold=0.3, distance_threshold=0.25)
    assert merged == [(older.instance_id, newer.instance_id)]
    assert newer.instance_id not in m.objects
    assert older.points_world.shape[0] == 4
    assert older.status == ObjectStatus.ACTIVE  # takes the stronger status
    assert older.hits == 2


def test_merge_duplicates_ignores_different_labels_and_far_objects():
    m = ObjectMap()
    m.spawn(np.array([0.0, 0.0, 10.0, 10.0]), np.array([[0.0, 0.0, 1.0], [0.5, 0.5, 1.5]]), "chair", 0.9, 0.0)
    m.spawn(np.array([0.0, 0.0, 10.0, 10.0]), np.array([[0.0, 0.0, 1.0], [0.5, 0.5, 1.5]]), "table", 0.9, 0.0)
    m.spawn(np.array([0.0, 0.0, 10.0, 10.0]), np.array([[9.0, 9.0, 1.0], [9.5, 9.5, 1.5]]), "chair", 0.9, 0.0)
    assert m.merge_duplicates() == []
    assert len(m.objects) == 3


def test_overlapping_duplicate_detections_do_not_confirm_on_one_frame():
    m = ObjectMap()
    points = np.array([[0., 0., 1.], [.1, .1, 1.1]])
    box = np.array([0., 0., 10., 10.])
    older = m.spawn(box, points, 'cup', .9, 1.)
    newer = m.spawn(box, points, 'cup', .9, 1.)
    assert m.merge_duplicates() == [(older.instance_id, newer.instance_id)]
    assert older.hits == 1
    m.confirm_tentative(older, min_hits=2)
    assert older.status == ObjectStatus.TENTATIVE


def test_distance_merge_respects_previous_coobservations():
    m = ObjectMap()
    a = _co_located(m, 'cup', [1., 2., 3.], np.array([[0., 0., 1.], [.05, .05, 1.05]]))
    _co_located(m, 'cup', [1., 2., 4.], a.points_world + np.array([.2, 0., 0.]))
    assert m.merge_duplicates() == []  # different latest stamps do not erase the co-observations


def test_tentative_instance_expires_when_never_corroborated():
    m = ObjectMap(tentative_max_age=2)
    K, T, depth = _identity_camera_looking_at_z()
    obj = m.spawn(np.array([40.0, 30.0, 60.0, 50.0]), np.array([[0.0, 0.0, 2.0]]), "chair", 0.9, stamp=0.0)
    for _ in range(2):
        m.update_unmatched(obj, K, T, depth)
        assert obj.status == ObjectStatus.TENTATIVE  # within its grace window, evidence still consistent
    m.update_unmatched(obj, K, T, depth)
    assert obj.status == ObjectStatus.DISAPPEARED


def test_point_outside_detected_region_is_pruned_by_membership():
    from semantic_mapping.types import Detection2D
    from semantic_mapping.tracking import init_track

    m = ObjectMap(tau_eps=0.1, prune_membership=-1.5)
    K, T, _ = _identity_camera_looking_at_z()
    depth = np.full((80, 100), 2.0)  # everything at 2 m: both points are geometrically "real"
    # One point projects to (50, 40) inside the box, the other to (90, 40) well outside it.
    points = np.array([[0.0, 0.0, 2.0], [0.8, 0.0, 2.0]])
    obj = m.spawn(np.array([40.0, 30.0, 60.0, 50.0]), points, "chair", 0.9, stamp=0.0)
    det = Detection2D(bbox=np.array([40.0, 30.0, 60.0, 50.0]), label="chair", score=0.9)

    for i in range(3):
        m.update_matched(obj, init_track(det.bbox), points[:1], det, 0.1 * (i + 1), K, T, depth)

    assert obj.points_world.shape[0] == 1
    assert np.allclose(obj.points_world[0], [0.0, 0.0, 2.0])
    assert obj.point_membership[0] > 0
    assert obj.point_log_odds[0] > 0  # the surviving point is also geometrically confirmed


def test_mask_detection_uses_mask_not_box_for_membership():
    from semantic_mapping.object_map import _inside_detection
    from semantic_mapping.types import Detection2D

    mask = np.zeros((80, 100), dtype=bool)
    mask[35:45, 45:55] = True
    det = Detection2D(bbox=np.array([0.0, 0.0, 100.0, 80.0]), label="chair", score=0.9, mask=mask)
    pixels = np.array([[50, 40], [90, 40], [-1, -1]])
    assert _inside_detection(pixels, det, margin_px=2.0).tolist() == [True, False, False]


def test_disappearance_counts_contradicted_points_even_after_pruning():
    """Most of an object's points are contradicted (and pruned); a few floor-
    contact points stay geometrically consistent. Survivors alone would look
    fully occupied -- the contradiction count must still flag disappearance."""
    m = ObjectMap(tau_eps=0.1, disappeared_occupied_fraction=0.2, prune_log_odds=-1.5)
    K, T, _ = _identity_camera_looking_at_z()
    # 9 points at z = 2 (will be contradicted by a farther reading), 1 at z = 5 (stays consistent).
    points = np.concatenate([np.tile([[0.0, 0.0, 2.0]], (9, 1)) + np.arange(9)[:, None] * [0.05, 0.0, 0.0],
                             [[0.0, 0.5, 5.0]]])
    obj = m.spawn(np.array([40.0, 30.0, 60.0, 50.0]), points, "chair", 0.9, stamp=0.0)
    obj.status = ObjectStatus.ACTIVE
    depth = np.full((80, 100), 5.0)
    for _ in range(4):
        m.update_unmatched(obj, K, T, depth)
    assert obj.points_contradicted >= 9
    assert obj.status == ObjectStatus.DISAPPEARED


def _compact_body():
    from semantic_mapping.geometry_utils import back_project_depth
    m = ObjectMap(dynamic_geometry_labels=['person'], dynamic_geometry_min_extent_fraction=.35)
    K, T, depth = _identity_camera_looking_at_z()
    mask = np.zeros_like(depth, dtype=bool)
    mask[10:61:5,49:52] = True  # sparse torso returns
    mask[52:61,40:61] = True    # dense foot/floor returns dominate the count
    points = back_project_depth(K, depth, mask)
    obj = m.spawn(np.array([40., 10., 61., 61.]), points, 'person', .9, 0.)
    obj.status = ObjectStatus.ACTIVE
    return m, obj, K, T, depth


def test_compact_body_retires_when_only_a_dense_floor_fragment_is_supported():
    m, obj, K, T, depth = _compact_body()
    old_box = obj.bbox3d.copy()
    depth[:52] = 8.  # torso is observed empty, feet still coincide with the floor
    m.update_unmatched(obj, K, T, depth)
    assert obj.status != ObjectStatus.DISAPPEARED  # one contradicting frame is not enough (review C3)
    m.update_unmatched(obj, K, T, depth)
    assert obj.status == ObjectStatus.DISAPPEARED
    np.testing.assert_array_equal(obj.bbox3d, old_box)  # history keeps the last body, not a shrinking fragment


def test_compact_body_keeps_unknown_occluded_and_out_of_view_geometry():
    for reading, in_view in [(0., True), (1., True), (8., False)]:
        m, obj, K, T, depth = _compact_body()
        points = obj.points_world.copy()
        depth[:] = reading
        for _ in range(35):
            m.update_unmatched(obj, K, T, depth, in_view=in_view)
        assert obj.status == ObjectStatus.OCCLUDED
        np.testing.assert_array_equal(obj.points_world, points)


def test_dynamic_merge_chooses_latest_geometry_not_latest_2d_detection():
    m = ObjectMap(dynamic_geometry_labels=['person'])
    box = np.array([0.,0.,10.,10.])
    old = m.spawn(box, np.array([[0.,0.,2.],[.1,.1,2.]]), 'person', .9, 1.)
    fresh = m.spawn(box, np.array([[0.,0.,2.1],[.1,.1,2.1]]), 'person', .9, 2.)
    old.latest_stamp = 3.  # a newer image had no usable depth
    expected = fresh.points_world.copy()
    m.merge_duplicates(distance_threshold=.25)
    assert old.latest_stamp == 3. and old.geometry_stamp == 2.
    np.testing.assert_array_equal(old.points_world, expected)


def test_bbox_is_padded_by_half_voxel_so_single_face_views_have_volume():
    m = ObjectMap(voxel_size=0.1)
    obj = m.spawn(np.array([0.0, 0.0, 10.0, 10.0]), np.array([[0.0, 0.0, 1.0], [0.0, 0.5, 1.5]]), "chair", 0.9, 0.0)
    dims = obj.bbox3d[3:] - obj.bbox3d[:3]
    assert np.allclose(dims, [0.1, 0.6, 0.6])


def _plane_instance(object_map, instance_id, label, x_center, depth_m):
    """A 0.4 m square of points facing the camera at z = depth_m (camera at the origin looking +z)."""
    xs, ys = np.meshgrid(np.linspace(-0.2, 0.2, 9), np.linspace(-0.2, 0.2, 9))
    points = np.stack([xs.ravel() + x_center, ys.ravel(), np.full(xs.size, depth_m)], axis=1)
    obj = object_map.spawn(np.array([0.0, 0.0, 10.0, 10.0]), points, label, 0.9, stamp=0.0)
    obj.status = ObjectStatus.ACTIVE
    assert obj.instance_id == instance_id
    return obj


def test_out_of_view_instances_get_no_evidence_and_culling_is_equivalent():
    import copy

    K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
    depth = np.full((120, 160), 8.0)  # surface far behind every object: free-space evidence for what is in view
    results = {}
    for cull in (True, False):
        object_map = ObjectMap(cull_out_of_view=cull)
        in_view = _plane_instance(object_map, 1, "box", 0.0, 2.0)
        far_right = _plane_instance(object_map, 2, "box", 5.0, 2.0)   # projects far outside the 160 px image
        behind = _plane_instance(object_map, 3, "box", 0.0, -2.0)     # behind the camera
        for obj in (in_view, far_right, behind):
            object_map.update_unmatched(obj, K, np.eye(4), depth)
        results[cull] = copy.deepcopy(object_map.objects)

    for instance_id in (1, 2, 3):
        a, b = results[True][instance_id], results[False][instance_id]
        np.testing.assert_array_equal(a.point_log_odds, b.point_log_odds)
        assert a.status == b.status and a.points_contradicted == b.points_contradicted
    assert np.all(results[True][1].point_log_odds < 0)          # in view: contradicted by the far surface
    assert np.all(results[True][2].point_log_odds == 0)         # out of view: untouched
    assert np.all(results[True][3].point_log_odds == 0)


def test_may_be_in_view_keeps_boxes_straddling_the_camera_plane():
    K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
    assert ObjectMap.may_be_in_view(np.array([-0.5, -0.5, 1.0, 0.5, 0.5, 2.0]), K, np.eye(4), (120, 160))
    assert not ObjectMap.may_be_in_view(np.array([5.0, -0.5, 1.0, 6.0, 0.5, 2.0]), K, np.eye(4), (120, 160))
    assert not ObjectMap.may_be_in_view(np.array([-0.5, -0.5, -3.0, 0.5, 0.5, -2.0]), K, np.eye(4), (120, 160))
    assert ObjectMap.may_be_in_view(np.array([-0.5, -0.5, -1.0, 0.5, 0.5, 1.0]), K, np.eye(4), (120, 160))


def test_box_views_preserve_corners_and_match_individual_projections(monkeypatch):
    from semantic_mapping.geometry_utils import invert_se3, project_bbox3d, se3_from_translation_quaternion

    rng = np.random.default_rng(94)
    K = np.array([[300., 1.75, 100.], [0., 290., 120.], [0., 0., 1.]])
    pose = se3_from_translation_quaternion(np.array([3., 4., 2.]), np.array([1., -2., 1., 3.]))
    lo = rng.uniform(-4., 10., size=(500, 3))
    boxes = np.column_stack((lo, lo + rng.random(lo.shape)))
    flags, views = ObjectMap.box_views(boxes, K, pose, (240, 200))
    for row, box in zip(views, boxes):
        extent, near = project_bbox3d(K, invert_se3(pose), box)
        np.testing.assert_array_equal(row[:4], extent)
        assert row[4] == near
    for backend in (native.object_kernels, None):
        monkeypatch.setattr(native, "object_kernels", backend)
        ref_flags, ref_views = ObjectMap.box_views(boxes, K, pose, (240, 200))
        np.testing.assert_array_equal(flags, ref_flags)
        np.testing.assert_array_equal(views, ref_views)
        outside = np.array([[-1.e20, 0., 1., -1.25, 1., 1.]])
        visible, envelope = ObjectMap.box_views(outside, np.eye(3), np.eye(4), (10, 10))
        assert not visible[0] and envelope[0, 2] == -1.25


def test_merge_duplicates_kdtree_candidates_match_exhaustive_pairs():
    object_map = ObjectMap()
    rng = np.random.default_rng(1)
    expected_drops = []
    next_id = 1
    for gx in range(6):
        for gy in range(5):
            base = np.array([3.0 * gx, 3.0 * gy, 0.0])
            points = base + rng.uniform(0.0, 0.5, size=(30, 3))
            obj = object_map.spawn(np.array([0, 0, 10, 10.0]), points, "crate", 0.9, 0.0)
            obj.status = ObjectStatus.ACTIVE
            next_id += 1
    live = sorted(object_map.objects.values(), key=lambda o: o.instance_id)
    for keep in live[:5]:  # five same-label duplicates, slightly offset: must merge into the older ID
        dup = object_map.spawn(np.array([0, 0, 10, 10.0]), keep.points_world + 0.03, "crate", 0.9, 1.0)
        dup.status = ObjectStatus.ACTIVE
        expected_drops.append((keep.instance_id, dup.instance_id))
    for keep in live[5:8]:  # three overlapping instances with a different label: never merged
        other = object_map.spawn(np.array([0, 0, 10, 10.0]), keep.points_world + 0.03, "barrel", 0.9, 1.0)
        other.status = ObjectStatus.ACTIVE

    merged = object_map.merge_duplicates(iou_threshold=0.3, distance_threshold=0.25)
    assert sorted(merged) == sorted(expected_drops)
    assert len(object_map.objects) == 30 + 3


def test_packed_voxel_keys_match_row_wise_unique_and_fall_back_out_of_range():
    from semantic_mapping.object_map import voxel_downsample_indices

    rng = np.random.default_rng(7)
    points = np.concatenate([rng.uniform(-5.0, 5.0, size=(5000, 3)), rng.uniform(-5.0, 5.0, size=(200, 3))])
    points[5000:] = points[:200] + 1e-4  # near-duplicates that share voxels with earlier points
    reference = np.sort(np.unique(np.floor(points / 0.05).astype(np.int64), axis=0, return_index=True)[1])
    assert np.array_equal(voxel_downsample_indices(points, 0.05), reference)

    far = points + np.array([80_000.0, 0.0, 0.0])  # beyond +-52 km at 5 cm: exact slow path
    reference_far = np.sort(np.unique(np.floor(far / 0.05).astype(np.int64), axis=0, return_index=True)[1])
    assert np.array_equal(voxel_downsample_indices(far, 0.05), reference_far)


def test_prepared_evidence_gives_the_same_update_and_is_ignored_once_stale():
    from semantic_mapping.tracking import init_track
    from semantic_mapping.types import Detection2D

    rng = np.random.default_rng(9)
    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    depth = rng.uniform(1.5, 2.5, size=(80, 100))
    depth[rng.random(depth.shape) < 0.1] = 0.0

    def build():
        m = ObjectMap(tau_eps=0.1, prune_membership=-1.5)
        for i in range(6):
            points = rng.normal([0.3 * i - 0.8, 0.0, 2.0], 0.15, size=(60, 3))
            obj = m.spawn(np.array([10.0 * i, 30.0, 10.0 * i + 20.0, 50.0]), points, "chair", 0.9, stamp=0.0)
            obj.point_log_odds = rng.normal(0.0, 1.0, obj.points_world.shape[0])
        return m

    state = rng.bit_generator.state
    plain = build()
    rng.bit_generator.state = state
    prepared = build()
    prepared.prepare_evidence(list(prepared.objects.values()), K, T, depth)
    det = Detection2D(bbox=np.array([20.0, 30.0, 40.0, 50.0]), label="chair", score=0.9)
    for m in (plain, prepared):
        objs = list(m.objects.values())
        m.update_matched(objs[0], init_track(det.bbox), np.zeros((0, 3)), det, 0.1, K, T, depth, in_view=True)
        for obj in objs[1:]:
            m.update_unmatched(obj, K, T, depth, in_view=True)
    for a, b in zip(plain.objects.values(), prepared.objects.values()):
        for name in ("points_world", "point_log_odds", "point_membership", "bbox3d"):
            assert np.array_equal(getattr(a, name), getattr(b, name))
        assert a.status == b.status

    # Stale preparations never apply: new points, or another depth image.
    obj = next(iter(prepared.objects.values()))
    prepared.prepare_evidence([obj], K, T, depth)
    assert prepared._prepared_classification(obj, K, T, depth) is not None
    assert prepared._prepared_classification(obj, K, T, depth.copy()) is None
    obj.points_world = obj.points_world.copy()
    assert prepared._prepared_classification(obj, K, T, depth) is None
    prepared.discard_prepared_evidence()
    assert prepared._prepared_classification(obj, K, T, depth) is None


def test_visible_bbox_is_where_the_depth_confirms_the_instance():
    K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    us, vs = np.meshgrid(np.arange(60, 100, 2), np.arange(40, 80, 2))
    points = np.column_stack(((us.ravel() - 80) * 0.02, (vs.ravel() - 60) * 0.02, np.full(us.size, 2.0)))
    m = ObjectMap(voxel_size=0.01)
    obj = m.spawn(np.array([60.0, 40.0, 100.0, 80.0]), points, "chair", 0.9, stamp=0.0)
    depth = np.full((120, 160), 8.0)
    depth[40:80, 60:100] = 2.0
    np.testing.assert_array_equal(m.visible_bbox(obj, K, T, depth), [60.0, 40.0, 99.0, 79.0])

    hidden = depth.copy()
    hidden[40:80, 70:100] = 1.0  # something nearer covers the right three quarters
    np.testing.assert_array_equal(m.visible_bbox(obj, K, T, hidden), [60.0, 40.0, 69.0, 79.0])
    m.prepare_evidence([obj], K, T, hidden)  # the batched classification gives the same box
    np.testing.assert_array_equal(m.visible_bbox(obj, K, T, hidden), [60.0, 40.0, 69.0, 79.0])
    m.discard_prepared_evidence()

    gone = np.full((120, 160), 8.0)  # seen through: nothing confirms it
    assert m.visible_bbox(obj, K, T, gone) is None and m.visible_bbox(obj, K, T, None) is None


def test_visible_bbox_keeps_points_without_a_reading_unless_something_nearer_hides_them():
    K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
    us, vs = np.meshgrid(np.arange(60, 100, 2), np.arange(40, 80, 2))
    points = np.column_stack(((us.ravel() - 80) * 0.02, (vs.ravel() - 60) * 0.02, np.full(us.size, 2.0)))
    m = ObjectMap(voxel_size=0.01)
    obj = m.spawn(np.array([60.0, 40.0, 100.0, 80.0]), points, "chair", 0.9, stamp=0.0)
    dropout = np.full((120, 160), 8.0)
    dropout[40:80, 60:100] = 0.0  # the chair's own depth is missing
    np.testing.assert_array_equal(m.visible_bbox(obj, K, np.eye(4), dropout), [60.0, 40.0, 99.0, 79.0])
    dropout[40:80, 70:100] = 1.0  # and something nearer covers its right three quarters
    np.testing.assert_array_equal(m.visible_bbox(obj, K, np.eye(4), dropout), [60.0, 40.0, 69.0, 79.0])


def _co_located(m, label, stamps, points=None):
    points = np.array([[0.0, 0.0, 2.0], [0.4, 0.4, 2.4]]) if points is None else points
    obj = m.spawn(np.array([60.0, 40.0, 100.0, 80.0]), points, label, 0.9, stamp=stamps[0])
    obj.match_stamps, obj.hits, obj.latest_stamp = list(stamps), len(stamps), stamps[-1]
    return obj


def test_instances_that_take_turns_being_detected_merge_whatever_their_labels():
    m = ObjectMap(voxel_size=0.05)
    sofa = _co_located(m, "sofa", [0.0, 0.1, 0.3, 0.4, 0.6])
    chair = _co_located(m, "chair", [0.2, 0.5])  # the sofa's flipped detections
    assert m.merge_duplicates() == []  # label-compatible duplicates only, by default
    assert m.merge_duplicates(alternating_min_overlap=0.5) == [(sofa.instance_id, chair.instance_id)]
    assert set(m.objects) == {sofa.instance_id} and m.stats["alternating_merges"] == 1
    assert sofa.label == "sofa" and sofa.label_belief["chair"] > 0.1  # later flips now reach the sofa
    assert sofa.match_stamps == [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6] and sofa.hits == 7


def test_instances_detected_together_or_handed_over_do_not_take_turns():
    def pair(sofa_stamps, cushion_stamps, points=None):
        m = ObjectMap(voxel_size=0.05)
        _co_located(m, "sofa", sofa_stamps)
        _co_located(m, "cushion", cushion_stamps, points)
        return m.merge_duplicates(alternating_min_overlap=0.5)

    assert not pair([0.0, 0.1, 0.3, 0.4], [0.2, 0.3])        # a cushion on the sofa: detected together at 0.3
    assert not pair([0.0, 0.1], [0.2, 0.3, 0.4])            # the sofa not seen since: a handover, not a flicker
    assert not pair([0.0, 0.1, 0.3], [0.2])                 # 2 frames since the cushion appeared: too little
    far = np.array([[3.0, 0.0, 2.0], [3.4, 0.4, 2.4]])
    assert not pair([0.0, 0.1, 0.3, 0.4], [0.2, 0.5], far)  # alternating, but elsewhere
    assert pair([0.0, 0.1, 0.3, 0.4], [0.2, 0.5])           # the same pair in place does merge


def test_shift_stamps_moves_match_stamps_too():
    m = ObjectMap()
    obj = _co_located(m, "chair", [1.0, 2.0])
    m.shift_stamps(-0.5)
    assert obj.match_stamps == [0.5, 1.5] and obj.first_seen_stamp == 0.5 and obj.latest_stamp == 1.5


def _established_chair(seen_through_frames=3, columns=(60, 100)):
    """A long-confirmed chair at 2 m covering pixels [60, 100) x [40, 80) of a 160x120 view (other columns on request)."""
    m = ObjectMap(voxel_size=0.01, disappeared_seen_through_frames=seen_through_frames)
    us, vs = np.meshgrid(np.arange(*columns, 2), np.arange(40, 80, 2))
    points = np.column_stack(((us.ravel() - 80) * 0.02, (vs.ravel() - 60) * 0.02, np.full(us.size, 2.0)))
    obj = m.spawn(np.array([columns[0], 40.0, columns[1], 80.0]), points, "chair", 0.9, stamp=0.0)
    obj.status, obj.point_log_odds = ObjectStatus.ACTIVE, np.full(len(obj.points_world), 8.0)
    return m, obj


def _view(left_quarter):
    """The chair's left quarter at the given depth (None: hidden too), the rest behind something 1 m away."""
    depth = np.full((120, 160), 8.0)
    depth[40:80, 60:100] = 1.0
    if left_quarter is not None:
        depth[40:80, 60:70] = left_quarter
    return depth


def test_an_undetected_object_whose_visible_part_is_seen_through_is_retired_however_much_is_hidden():
    K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
    gone = _view(5.0)  # the visible quarter shows the wall behind where the chair was
    m, obj = _established_chair()
    for frame in range(3):
        m.update_unmatched(obj, K, np.eye(4), gone, in_view=True)
        assert obj.seen_through_frames == frame + 1
        assert obj.status == (ObjectStatus.DISAPPEARED if frame == 2 else ObjectStatus.ACTIVE)
    assert np.mean(obj.point_log_odds >= 0) > 0.6  # the hidden three quarters still look occupied

    m, obj = _established_chair(seen_through_frames=0)  # the occupied fraction alone keeps it
    for _ in range(5):
        m.update_unmatched(obj, K, np.eye(4), gone, in_view=True)
    assert obj.status != ObjectStatus.DISAPPEARED


def test_seen_through_frames_need_the_visible_part_empty_and_reset_on_a_confirmation_or_detection():
    from semantic_mapping.tracking import init_track
    from semantic_mapping.types import Detection2D

    K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])
    gone, there, hidden = _view(5.0), _view(2.0), _view(None)

    def run(views):
        m, obj = _established_chair()
        for view in views:
            m.update_unmatched(obj, K, np.eye(4), view, in_view=True)
        return obj

    assert run([there] * 5).status == ObjectStatus.ACTIVE      # present, partly hidden: never votes itself away
    assert run([hidden] * 5).seen_through_frames == 0          # nothing checked, nothing counted
    obj = run([gone, hidden, gone, gone])                      # hidden frames neither count nor reset
    assert obj.seen_through_frames == 3 and obj.status == ObjectStatus.DISAPPEARED
    obj = run([gone, gone, there, gone, gone])                 # a confirmed view starts the count over
    assert obj.seen_through_frames == 2 and obj.status != ObjectStatus.DISAPPEARED

    m, obj = _established_chair()
    m.update_unmatched(obj, K, np.eye(4), gone, in_view=True)
    detection = Detection2D(bbox=np.array([60.0, 40.0, 100.0, 80.0]), label="chair", score=0.9)
    m.update_matched(obj, init_track(detection.bbox), np.zeros((0, 3)), detection, 0.1, K, np.eye(4), there)
    assert obj.seen_through_frames == 0


def test_a_seen_through_frame_counts_by_how_the_rest_of_the_view_agrees_with_the_map():
    K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]])

    def with_table(table_depth, depth=None, columns=(60, 100)):
        """The chair's view (the removed chair's by default) plus a table 3 m away at pixels [110, 150) x [40, 80)."""
        m, chair = _established_chair(columns=columns)
        us, vs = np.meshgrid(np.arange(110, 150, 2), np.arange(40, 80, 2))
        table = m.spawn(np.array([110.0, 40.0, 150.0, 80.0]), np.column_stack(
            ((us.ravel() - 80) * 0.03, (vs.ravel() - 60) * 0.03, np.full(us.size, 3.0))), "table", 0.9, stamp=0.0)
        depth, pose = (_view(5.0) if depth is None else depth), np.eye(4)
        depth[40:80, 110:150] = table_depth
        m.prepare_evidence([chair, table], K, pose, depth)
        m.update_unmatched(chair, K, pose, depth, in_view=True)
        return m, chair

    _m, chair = with_table(3.0)  # the table is where the map has it: the chair's empty spot is a removal
    assert chair.status == ObjectStatus.DISAPPEARED
    _m, chair = with_table(6.0)  # the table is seen through too: the frame disagrees with the whole map
    assert chair.seen_through_frames == 0 and chair.status != ObjectStatus.DISAPPEARED
    dark = np.full((120, 160), 8.0)  # a chair that returns no depth: only its outline column rounds onto the wall
    dark[40:80, 61:100] = 0.0
    _m, chair = with_table(3.0, dark)  # the depth never read the chair: one frame of three
    assert chair.seen_through_frames == 1 and chair.status != ObjectStatus.DISAPPEARED
    # A chair almost wholly past the image's right border: its one column in view sees the wall behind it.
    _m, chair = with_table(3.0, np.full((120, 160), 8.0), columns=(158, 240))
    assert chair.seen_through_frames == 1 and chair.status != ObjectStatus.DISAPPEARED
    m, chair = _established_chair()  # nothing else in view to tell: one frame of three
    depth, pose = _view(5.0), np.eye(4)
    m.prepare_evidence([chair], K, pose, depth)
    m.update_unmatched(chair, K, pose, depth, in_view=True)
    assert chair.seen_through_frames == 1 and chair.status != ObjectStatus.DISAPPEARED
