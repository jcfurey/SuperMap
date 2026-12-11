"""One-sided plane and physical edge references: no invented centroid."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from semantic_mapping import native
from semantic_mapping.landmarks import LandmarkScan
from semantic_mapping.structural_landmarks import (
    StructuralPolicy, StructuralObject, StructuralTracker, fit_planes, adjacent_edge,
    review_edges, patch_overlap, angle,
)
from semantic_mapping.persistent_obb import ObbContext
from .test_landmarks import synthetic_face, CENTER, BASIS, DIMS, POLICY, CONTEXT
from .test_persistent_obb import mapper, spawn


STRUCT = StructuralPolicy()


def plane(view,capture,**kwargs):
    raw,scan = synthetic_face(0,1,view,capture,**kwargs)
    samples = fit_planes(raw,scan,capture,"left",CONTEXT,STRUCT,POLICY)
    assert len(samples) == 1
    return samples[0]


def build_plane(r):
    for view,capture in [(-1.5,1),(0.,2)]:
        held,attempts = r.observe([plane(view,capture)],STRUCT,POLICY)
        assert not held
    assert r.planes[1].reference is not None
    return r.planes[1].reference


def test_one_sided_plane_freezes_without_opposed_face_or_centroid():
    r = StructuralObject(1,"building",CONTEXT)
    ref = build_plane(r)
    assert angle(ref.normal_world,BASIS[:,0]) < 1e-6
    assert ref.offset_world == pytest.approx(CENTER@BASIS[:,0]+DIMS[0]/2.,abs=1e-9)
    early,diag = r.observe([plane(1.5,3)],STRUCT,POLICY)
    assert not early and diag[0]["reason"] == "same_pass_holdout"
    late,diag = r.observe([plane(1.5,12)],STRUCT,POLICY)
    assert len(late) == 1 and diag[0]["reason"] == "independent_revisit_agrees"
    assert r.planes[1].reference is ref  # frozen prior
    assert abs(late[0][1].distance_residual_m) < 1e-9
    rec = r.record(STRUCT,POLICY)
    assert rec["phase"] == "review_ready" and rec["geometry_qualified"]
    assert rec["canonical_center_world"] is None and not rec["localization_qualified"]
    p = rec["planes"][0]
    assert len(p["translation_observable_basis"]) == 1
    assert len(p["translation_nullspace_world"]) == 2
    assert not set(rec["reference_anchors"]).intersection(h["sample"]["capture_id"] for h in p["heldout"])
    assert not r.observe([plane(1.5,13)],STRUCT,POLICY)[0]  # repeated viewpoint


def test_local_plane_independent_of_translation_prior_and_conflict_revokes():
    r = StructuralObject(1,"building",CONTEXT);build_plane(r)
    a = plane(1.5,12)
    b = plane(1.5,12,pose_shift=.40*BASIS[:,0])
    np.testing.assert_allclose(a.normal_local,b.normal_local,atol=1e-10)
    assert a.offset_local == pytest.approx(b.offset_local,abs=1e-10)
    held,diag = r.observe([b],STRUCT,POLICY)
    assert not held and diag[0]["reason"] == "heldout_plane_conflict"
    assert r.planes[1].revoked and not r.anchors()


def test_revoked_pending_match_can_be_reclaimed_in_same_scan():
    obj = StructuralObject(1, "building", CONTEXT)
    build_plane(obj)
    for i in range(1, STRUCT.max_planes_per_object):
        obj.observe([plane(0., 2 + i, pose_shift=(4 * i) * BASIS[:, 1])], STRUCT, POLICY)
    assert len(obj.planes) == STRUCT.max_planes_per_object
    other = obj.planes[2]
    # The first patch matches the frozen plane, the second makes it
    # ambiguous and the third requires the revoked slot.
    raw, scan = synthetic_face(0, 1, 1.5, 12)
    rotation = scan.T_world_from_cloud[:3, :3]
    points = np.vstack([raw + (d * BASIS[:, 0]) @ rotation for d in (0., .4, .8)])
    samples = fit_planes(points, scan, 12, "left", CONTEXT, STRUCT, POLICY)
    assert len(samples) == 3
    held, attempts = obj.observe(samples, STRUCT, POLICY)
    assert not held and any(row["reason"] == "ambiguous_plane_correspondence" for row in attempts)
    assert 1 not in obj.planes and len(obj.planes) == STRUCT.max_planes_per_object
    assert obj.planes[2] is other and not other.revoked


def test_coplanar_but_disjoint_patch_does_not_validate_reference():
    r = StructuralObject(1,"building",CONTEXT);ref = build_plane(r)
    # Same orientation, different section of a wall.
    b = plane(1.5,12,pose_shift=4.*BASIS[:,1])
    assert patch_overlap(b.witnesses_world,ref.witnesses_world,ref.normal_world,STRUCT) == 0.
    held,_ = r.observe([b],STRUCT,POLICY)
    assert not held and len(r.planes) == 2 and not r.planes[1].ready(POLICY)


def corner(view,capture):
    patches = []
    for axis in (0,1):
        other = [i for i in range(3) if i != axis]
        u,v = np.meshgrid(*[np.linspace(-DIMS[j]*.5,DIMS[j]*.5,23) for j in other])
        q = np.zeros((u.size,3));q[:,axis] = DIMS[axis]/2
        q[:,other[0]] = u.ravel();q[:,other[1]] = v.ravel()
        patches.append(q@BASIS.T+CENTER)
    points = np.vstack(patches)
    origin = CENTER+BASIS@np.array([4.+view,4.-view,.2])
    R = Rotation.from_euler("xyz",[.1,-.2,.23*view]).as_matrix()
    raw = (points-origin)@R
    T = np.eye(4);T[:3,:3] = R;T[:3,3] = origin
    scan = LandmarkScan(capture*10**9,"lidar",0,T,raw,raw,np.zeros((1,1)),.05)
    fit = fit_planes(raw,scan,capture,"left",CONTEXT,STRUCT,POLICY)
    assert len(fit) == 2
    return sorted(fit,key=lambda a:angle(a.normal_world,BASIS[:,0]))


def test_corner_requires_coobserved_nearby_patches_and_separate_revisit():
    r = StructuralObject(1,"building corner",CONTEXT)
    for view,capture in [(-1.2,1),(0.,2)]:
        samples = corner(view,capture)
        assert adjacent_edge(*samples,STRUCT) is not None
        held,_ = r.observe(samples,STRUCT,POLICY)
        assert not held
    edges = review_edges(r.planes,STRUCT,POLICY)
    assert len(edges) == 1 and edges[0]["phase"] == "reference_ready"
    held,_ = r.observe(corner(1.2,12),STRUCT,POLICY)
    assert len(held) == 2
    row = r.record(STRUCT,POLICY)
    assert len(row["edges"]) == 1 and row["edges"][0]["geometry_qualified"]
    edge = row["edges"][0]
    assert edge["canonical_center_world"] is None
    d = np.asarray(edge["direction_world"])
    assert abs(d[2]) > .99
    expected = CENTER+BASIS@np.array([DIMS[0]/2,DIMS[1]/2,0.])
    point = np.asarray(edge["point_on_line_world"])
    diff = point-expected
    assert np.linalg.norm(diff-d*(diff@d)) < .02
    basis = np.asarray(edge["translation_observable_basis"])
    np.testing.assert_allclose(basis@d,np.zeros(2),atol=1e-9)
    assert len(edge["heldout"]) == 1 and edge["heldout"][0]["line_residual_m"] < .02


def test_infinite_planes_without_measured_edge_do_not_form_corner():
    a,b = corner(0.,1)
    e = adjacent_edge(a,b,STRUCT)
    assert e
    point = np.asarray(e["point_on_line_local"]);d = np.asarray(e["direction_local"])
    p = np.asarray(a.witnesses_local);delta = p-point
    far = np.linalg.norm(delta-(delta@d)[:,None]*d,axis=1) > STRUCT.edge_gap_m+.1
    assert np.count_nonzero(far) >= 3
    a2 = replace(a,witnesses_local=tuple(tuple(v) for v in p[far]))
    assert adjacent_edge(a2,b,STRUCT) is None
    assert adjacent_edge(a,replace(b,capture_id=2),STRUCT) is None


def test_cross_plane_reference_capture_removes_prior_holdout_credit():
    r = StructuralObject(1,"building corner",CONTEXT)
    for view,capture in [(-1.2,1),(0.,2)]:
        a,b = corner(view,capture);r.observe([a],STRUCT,POLICY)
    a,b = corner(1.2,12);r.observe([a,b],STRUCT,POLICY)
    assert r.planes[1].holdouts
    _,b = corner(-1.2,13);r.observe([b],STRUCT,POLICY)
    assert r.planes[2].reference is not None and not r.planes[1].holdouts


def test_geometry_gate_does_not_require_confirmed_obb_and_corrects_review_only(tmp_path):
    from semantic_mapping.structural_landmarks import _eligible
    p = mapper();p.enable_landmark_review(POLICY);p.enable_structural_review(STRUCT)
    obj = spawn(p,label="building");obj.label_belief = {"building":1.}
    # Trusted measured point identity, but no OBB yet.
    assert obj.obb_state is None
    assert _eligible(obj,p.object_map,POLICY) is None
    r = StructuralObject(obj.instance_id,"building",CONTEXT);build_plane(r)
    p._structural_tracker.entries[obj.instance_id] = r
    assert 1 in p.used_captures() and 1 not in p.used_captures(include_landmarks=False)
    assert not p.apply_pose_corrections({},obb_context=ObbContext("map","graph",2),landmark_invalid_anchors={1})
    assert p._landmark_correction_changed and r.revoked and not r.anchors()
    p.save(tmp_path/"map")
    h = p.load(tmp_path/"map",resume=False)
    assert h["metadata"]["structural_landmark_review"]["records"][0]["phase"] == "revoked"
    assert not p._structural_tracker.entries


@pytest.mark.skipif(native.object_obb_kernels is None,reason="native normal kernel unavailable")
def test_native_reference_plane_parity(monkeypatch):
    a = corner(0.,1)
    monkeypatch.setattr(native,"object_obb_kernels",None)
    b = corner(0.,1)
    assert len(a) == len(b) == 2
    for x,y in zip(a,b):
        np.testing.assert_allclose(x.normal_local,y.normal_local,atol=1e-9)
        assert x.offset_local == pytest.approx(y.offset_local,abs=1e-9)


def test_graph_retains_source_plane_evidence_and_revalidates_holdout():
    from semantic_mapping.structural_landmarks import revalidate_plane
    from collections import Counter
    r = StructuralObject(1,"building",CONTEXT)
    build_plane(r)
    r.observe([plane(1.5,12)],STRUCT,POLICY)
    p = r.planes[1];assert p.ready(POLICY)
    original = list(p.samples);hold = p.holdouts[0].sample
    oldref = p.reference
    d = np.eye(4);d[:3,3] = [.3,-.4,.1]
    counts = Counter()
    revalidate_plane(p,{1:d,2:d,12:d},set(),ObbContext("map","graph",2),r.reference_anchors(),STRUCT,POLICY,counts)
    assert p.ready(POLICY) and p.reference.capture_ids == oldref.capture_ids
    assert p.reference.frozen_stamp_ns == oldref.frozen_stamp_ns
    assert counts["reprojected_samples"] == 3 and counts["revalidated_holdouts"] == 1
    for a,b in zip(original,p.samples):
        assert a.witnesses_local == b.witnesses_local and a.normal_local == b.normal_local and a.offset_local == b.offset_local
        assert a.acquisition_origin_world == b.acquisition_origin_world
        np.testing.assert_allclose(b.support_center_world,np.asarray(a.support_center_world)+d[:3,3])
        assert b.graph_revision == 2 and b.acquisition_graph_revision == 1
    assert p.holdouts[0].sample.witnesses_local == hold.witnesses_local
    # A noncoherent correction to the holdout revokes credit, not training.
    bad = np.eye(4);bad[:3,3] = BASIS[:,0]*.4
    revalidate_plane(p,{12:bad},set(),ObbContext("map","graph",3),r.reference_anchors(),STRUCT,POLICY,counts)
    assert p.reference is not None and not p.ready(POLICY)
    assert len(p.rejected_holdouts) == 1 and p.rejected_holdouts[0].reason == "graph_holdout_inconsistent"
    # A later inverse correction cannot promote a rejected holdout again.
    revalidate_plane(p,{12:np.linalg.inv(bad)},set(),ObbContext("map","graph",4),r.reference_anchors(),STRUCT,POLICY,counts)
    assert not p.holdouts and not p.ready(POLICY)
    assert len(p.rejected_holdouts) == 1
    assert p.rejected_holdouts[0].sample.witnesses_local == hold.witnesses_local


def test_graph_nonuniform_training_deformation_revokes():
    from semantic_mapping.structural_landmarks import revalidate_plane
    from collections import Counter
    r = StructuralObject(1,"building",CONTEXT);build_plane(r)
    p = r.planes[1];d = np.eye(4);d[:3,3] = .5*BASIS[:,0]
    counts = Counter()
    revalidate_plane(p,{2:d},set(),ObbContext("map","graph",2),r.reference_anchors(),STRUCT,POLICY,counts)
    assert p.revoked and not p.anchors() and counts["revoked_planes"] == 1


def test_review_only_graph_delta_does_not_change_canonical_geometry():
    p = mapper();p.enable_landmark_review(POLICY);p.enable_structural_review(STRUCT)
    obj = spawn(p,label="building");obj.label_belief = {"building":1.}
    r = StructuralObject(obj.instance_id,"building",CONTEXT)
    r.observe([plane(-1.5,1)],STRUCT,POLICY)
    p._structural_tracker.entries[obj.instance_id] = r
    before = obj.points_world.copy();state = r.planes[1].samples[0]
    d = np.eye(4);d[0,3] = .02
    assert not p.apply_pose_corrections({},obb_context=ObbContext("map","graph",2),review_deltas={1:d})
    assert p._landmark_correction_changed and not r.revoked
    np.testing.assert_array_equal(obj.points_world,before)
    assert r.planes[1].samples[0].witnesses_local == state.witnesses_local
    assert r.planes[1].samples[0].graph_revision == 2


def test_legacy_graph_revocation_ablation():
    p = mapper();p.enable_landmark_review(POLICY)
    p.enable_structural_review(replace(STRUCT,retain_across_graph_corrections=False))
    obj = spawn(p,label="building");obj.label_belief = {"building":1.}
    r = StructuralObject(obj.instance_id,"building",CONTEXT);r.observe([plane(-1.5,1)],STRUCT,POLICY)
    p._structural_tracker.entries[obj.instance_id] = r
    d = np.eye(4);d[0,3] = .02
    p.apply_pose_corrections({},obb_context=ObbContext("map","graph",2),review_deltas={1:d})
    assert r.revoked and r.reason == "graph_corrected_reference"


def test_coherent_graph_correction_preserves_physical_corner_rank():
    from types import SimpleNamespace
    from semantic_mapping.object_map import ObjectStatus
    tracker = StructuralTracker(STRUCT,POLICY,context=CONTEXT)
    r = StructuralObject(1,"building",CONTEXT)
    for view,capture in [(-1.2,1),(0.,2),(1.2,12)]:
        r.observe(corner(view,capture),STRUCT,POLICY)
    r.last_capture = 12;r.last_stamp_ns = 12*10**9;r.last_observed = 12.
    tracker.entries[1] = r
    before = r.record(STRUCT,POLICY)
    assert before["edges"][0]["geometry_qualified"]
    d = np.eye(4);d[:3,:3] = Rotation.from_euler("z",.2).as_matrix();d[:3,3] = [.3,-.4,.1]
    obj = SimpleNamespace(label="building",label_belief={"building":1.},status=ObjectStatus.ACTIVE,
                        points_world=np.array([CENTER]),point_capture=np.array([1]),
                        bbox3d=np.array([CENTER-20.,CENTER+20.]).ravel())
    m = SimpleNamespace(objects={1:obj},is_dynamic=lambda o:False,has_trusted_geometry=lambda o:True)
    assert tracker.correct(m,{1:d,2:d,12:d},ObbContext("map","graph",2))
    edge = r.record(STRUCT,POLICY)["edges"][0]
    assert edge["geometry_qualified"] and len(edge["translation_observable_basis"]) == 2
    assert len(edge["heldout"]) == len(before["edges"][0]["heldout"]) == 1
    assert (r.last_capture,r.last_stamp_ns,r.last_observed) == (12,12*10**9,12.)
    assert tracker.last_measurements == []
    p = np.asarray(edge["point_on_line_world"])
    expected = d[:3,:3]@before["edges"][0]["point_on_line_world"]+d[:3,3]
    direction = np.asarray(edge["direction_world"])
    np.testing.assert_allclose((p-expected)-((p-expected)@direction)*direction,0.,atol=1e-8)
    assert tracker.correction_stats["revalidated_holdouts"] == 2


def test_unplaced_holdout_is_retained_without_anchor_or_credit():
    from collections import Counter
    from semantic_mapping.structural_landmarks import revalidate_plane
    r = StructuralObject(1,"building",CONTEXT);build_plane(r)
    r.observe([plane(1.5,12)],STRUCT,POLICY)
    p = r.planes[1];assert p.ready(POLICY)
    held = p.holdouts[0].sample
    revalidate_plane(p,{}, {12},ObbContext("map","graph",2),
                     r.reference_anchors(),STRUCT,POLICY,Counter())
    assert p.anchors() == {1,2} and not p.ready(POLICY)
    h = p.rejected_holdouts[0]
    assert not h.placement_valid and h.sample == held
    # An invalidated placement is never revived from a later graph revision.
    revalidate_plane(p,{12:np.eye(4)},set(),ObbContext("map","graph",3),
                     r.reference_anchors(),STRUCT,POLICY,Counter())
    assert p.anchors() == {1,2} and p.rejected_holdouts[0] == h
