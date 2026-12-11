"""O4: independent measured face evidence, frozen axes and conservative gates."""
import json
import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from semantic_mapping import landmarks, native
from semantic_mapping.landmarks import (
    LandmarkPolicy, LandmarkRecord, LandmarkScan, fit_face_samples, independent,
    mask_returns, visible_return_indices,
)
from semantic_mapping.persistent_obb import ObbContext
from semantic_mapping.types import CameraIntrinsics, Detection2D, Observation, StampedPose
from .test_persistent_obb import mapper, spawn, confirm

CONTEXT = ObbContext("map","graph",1)
POLICY = LandmarkPolicy()
CENTER = np.array([4.,-2.,1.7])
YAW = .37
BASIS = Rotation.from_euler("z",YAW).as_matrix()
DIMS = np.array([1.6,1.2,1.0])


def synthetic_face(axis,side,view,capture,width=None,shift=0.,pose_shift=None):
    """An actual rectangular plane, in a rotated and translated scan frame."""
    dims = DIMS.copy()
    if width is not None:
        dims[axis] = width
    other = [i for i in range(3) if i != axis]
    u,v = np.meshgrid(*[np.linspace(-dims[j]*.45,dims[j]*.45,17) for j in other])
    points = np.zeros((u.size,3))
    points[:,axis] = side*dims[axis]/2.+shift
    points[:,other[0]] = u.ravel();points[:,other[1]] = v.ravel()
    world = points@BASIS.T+CENTER
    local_origin = np.zeros(3);local_origin[axis] = side*4.
    local_origin[other[0]] = view
    source = CENTER+BASIS@local_origin
    R = Rotation.from_euler("xyz",[.12,-.24,.17*view]).as_matrix()
    raw = (world-source)@R
    pose = np.eye(4);pose[:3,:3] = R;pose[:3,3] = source
    if pose_shift is not None:
        pose[:3,3] += pose_shift
    scan = LandmarkScan(int(capture)*10**9,"lidar",0,pose,raw,raw,np.zeros((1,1)),.05)
    return raw,scan


def sample(axis,side,view,capture,**kwargs):
    raw,scan = synthetic_face(axis,side,view,capture,**kwargs)
    result = fit_face_samples(raw,scan,capture,"left",CONTEXT,BASIS,POLICY)
    assert len(result) == 1
    face = result[0]
    assert (face.axis,face.side) == (axis,side)
    assert face.points >= POLICY.min_face_points
    assert face.patches >= POLICY.min_face_patches
    return face


def build_axis(record,axis,capture=1):
    for i,(side,view) in enumerate([(-1,-1.5),(-1,0.),(1,-1.5),(1,0.)]):
        measurements,_ = record.observe([sample(axis,side,view,capture+i)],POLICY)
        assert not measurements  # no capture can validate its just-created reference
    assert axis in record.references
    return capture+4


@pytest.mark.parametrize("axis",[0,1,2])
def test_frozen_opposed_face_coordinate_requires_disjoint_holdout(axis):
    rec = LandmarkRecord(1,"bench",YAW,CONTEXT,basis_anchors=(0,))
    n = build_axis(rec,axis)
    ref = rec.references[axis]
    assert rec.phase == "reference_ready" and rec.qualified_axes(POLICY) == ()
    assert ref.midpoint == pytest.approx(CENTER@BASIS[:,axis],abs=1e-9)
    assert ref.half_width == pytest.approx(DIMS[axis]/2.,abs=1e-9)
    assert ref.sigma_m >= POLICY.uncertainty_floor_m
    a,_ = rec.observe([sample(axis,-1,1.5,n)],POLICY)
    assert len(a) == 1 and abs(a[0].residual_m) < 1e-9
    assert rec.phase == "reference_ready"
    # Same scan and duplicate viewpoints cannot confirm another side.
    repeated,_ = rec.observe([sample(axis,-1,1.5,n)],POLICY)
    assert not repeated
    repeated,_ = rec.observe([sample(axis,-1,1.5,n+1)],POLICY)
    assert not repeated
    b,_ = rec.observe([sample(axis,1,1.5,n+2)],POLICY)
    assert len(b) == 1 and rec.phase == "review_ready" and rec.qualified_axes(POLICY) == (axis,)
    assert rec.references[axis] is ref  # frozen, never fused with holdout
    row = rec.record(POLICY)
    assert row["canonical_coordinates"][axis] == pytest.approx(ref.midpoint)
    assert row["center_world"] is None and len(row["observable_axes"]) == 1
    assert row["geometry_qualified"] is True and row["localization_qualified"] is False
    assert set(row["reference_anchors"]).isdisjoint(h["sample"]["capture_id"] for h in row["heldout"])
    assert all(h["measurement_sigma_m"] >= POLICY.uncertainty_floor_m for h in row["heldout"])
    json.dumps(row,allow_nan=False)


def test_all_three_opposed_axes_required_for_full_center():
    rec = LandmarkRecord(1,"bench",YAW,CONTEXT)
    n = 1
    for axis in range(3):
        n = build_axis(rec,axis,n)
        for side in (-1,1):
            rec.observe([sample(axis,side,1.5,n)],POLICY);n += 1
        if axis < 2:
            assert rec.record(POLICY)["center_world"] is None
    row = rec.record(POLICY)
    np.testing.assert_allclose(row["center_world"],CENTER,atol=1e-9)
    assert len(row["observable_axes"]) == 3 and row["localization_qualified"] is False


def test_one_face_or_thin_panel_never_invents_center():
    rec = LandmarkRecord(1,"traffic sign",YAW,CONTEXT)
    for c,view in enumerate([-1.5,0.,1.5],1):
        rec.observe([sample(0,1,view,c)],POLICY)
    assert rec.phase == "collecting" and not rec.references
    assert rec.record(POLICY)["canonical_coordinates"] == [None,None,None]
    thin = LandmarkRecord(2,"traffic sign",YAW,CONTEXT)
    for c,(side,view) in enumerate([(-1,-1.5),(-1,0.),(1,-1.5),(1,0.)],1):
        thin.observe([sample(0,side,view,c,width=.02)],POLICY)
    assert not thin.references and thin.record(POLICY)["center_world"] is None
    assert thin.reason == "degenerate_or_uncertain_face_pair"


def test_view_independence_and_holdout_conflict_revocation():
    rec = LandmarkRecord(1,"bench",YAW,CONTEXT)
    n = build_axis(rec,0)
    a = sample(0,-1,1.5,n)
    assert independent(a,rec.samples[(0,-1)],POLICY)
    assert not independent(a,[replace(a,capture_id=n-1)],POLICY)
    assert not independent(a,[replace(a,capture_id=n-1,stamp_ns=a.stamp_ns-10**9)],POLICY)
    # Same raw measurement with a different translation prior: no change in
    # local plane, but the mapped residual disagrees with the frozen reference.
    b = sample(0,-1,1.5,n,pose_shift=BASIS[:,0]*.4)
    np.testing.assert_allclose(a.normal_local,b.normal_local,atol=1e-12)
    assert a.projection_local == pytest.approx(b.projection_local,abs=1e-12)
    assert a.plane_offset_local == pytest.approx(b.plane_offset_local,abs=1e-12)
    assert b.coordinate_world-a.coordinate_world == pytest.approx(.4)
    old = rec.generation
    measurements,reason = rec.observe([b],POLICY)
    assert not measurements and reason == "heldout_face_conflict"
    assert rec.phase == "revoked" and rec.generation > old and not rec.anchors()


def test_cross_axis_capture_cannot_be_both_reference_and_holdout():
    rec = LandmarkRecord(1,"bench",YAW,CONTEXT)
    n = build_axis(rec,0)
    # Exact same capture can see two faces. It initially validates axis 0,
    # but when axis 1 later uses that capture as reference, remove its credit.
    a = sample(0,-1,1.5,n);b = sample(1,-1,-1.5,n)
    rec.observe([a,b],POLICY)
    assert rec.holdouts[(0,-1)]
    for i,(side,view) in enumerate([(-1,0.),(1,-1.5),(1,0.)],n+1):
        rec.observe([sample(1,side,view,i)],POLICY)
    assert 1 in rec.references and not rec.holdouts[(0,-1)]


def test_selects_original_visible_returns_not_lifted_depth_or_mask_edges():
    intr = CameraIntrinsics(20.,20.,10.,10.,21,21)
    cam = np.array([[.01,.02,2.],[.02,.04,4.],[.4,0.,2.],[0.,.4,2.],[-.4,0.,2.]])
    # Source frame differs from camera coordinates.
    raw = cam+np.array([8.,-1.,.3])
    depth = np.zeros((21,21));depth[10,10] = 2.;depth[10,14] = 2.;depth[14,10] = 2.;depth[10,6] = 2.
    depth[11,11] = 2.  # Filled/unmeasured pixel must not invent a point.
    scan = LandmarkScan(1,"lidar",0,np.eye(4),raw,cam,depth,.05)
    m = np.zeros_like(depth,dtype=bool);m[5:15,5:15] = True
    d = Detection2D(np.array([5.,5.,15.,15.]),"bench",.9,mask=m)
    projected = visible_return_indices(scan,intr)
    from semantic_mapping.landmarks import mask_return_indices
    np.testing.assert_array_equal(mask_return_indices(projected,d),[0,4])
    got = mask_returns(scan,projected,d)
    np.testing.assert_array_equal(got,raw[[0,4]])
    assert not len(mask_returns(scan,projected,replace(d,observed=False)))
    assert not len(mask_returns(scan,projected,replace(d,mask=None)))


def test_registry_revokes_on_graph_changes_and_map_load(tmp_path):
    p = mapper();p.enable_landmark_review(POLICY)
    obj = spawn(p,label="bench");obj.label_belief = {"bench":1.}
    confirm(p,obj)
    t = p._landmark_tracker
    rec = LandmarkRecord(obj.instance_id,"bench",obj.obb_state.estimate.yaw,CONTEXT,basis_anchors=(10,))
    build_axis(rec,0,20)
    t.entries[obj.instance_id] = rec
    anchor = rec.references[0].capture_ids[0]
    assert anchor in p.used_captures() and anchor not in p.used_captures(include_landmarks=False)
    assert not p.apply_pose_corrections({},obb_context=ObbContext("map","graph",2))
    assert rec.phase == "reference_ready"
    # A graph-invalid review-only anchor revokes without canonical map correction.
    assert not p.apply_pose_corrections({},obb_context=ObbContext("map","graph",3),
                                        landmark_invalid_anchors={anchor})
    assert p._landmark_correction_changed and rec.phase == "revoked" and not t.used_captures()
    p.save(tmp_path/"map")
    header = p.load(tmp_path/"map",resume=False)
    assert header["metadata"]["landmark_review"]["records"][0]["phase"] == "revoked"
    assert not p._landmark_tracker.entries  # never restore trust in review data


def test_static_and_lifecycle_gates():
    p = mapper();p.enable_landmark_review(POLICY)
    t = p._landmark_tracker
    car = spawn(p,label="car");confirm(p,car)
    assert landmarks._eligible(car,p.object_map,POLICY) == "not_static_candidate"
    bench = spawn(p,label="bench");confirm(p,bench)
    bench.label_belief = {"bench":.55,"chair":.45}
    assert landmarks._eligible(bench,p.object_map,POLICY) == "ambiguous_label"
    bench.label_belief = {"bench":1.}
    assert landmarks._eligible(bench,p.object_map,POLICY) is None
    rec = LandmarkRecord(bench.instance_id,"bench",bench.obb_state.estimate.yaw,CONTEXT,basis_anchors=(10,))
    t.entries[bench.instance_id] = rec
    bench.is_moving = True
    assert landmarks._eligible(bench,p.object_map,POLICY) == "moving_or_dynamic"
    obs = Observation(3.,StampedPose(3.,np.eye(4)),CameraIntrinsics(10.,10.,8.,8.,16,16),
                    detections_evaluated=False)
    t.update(p.object_map,obs,{},[],[],set(),CONTEXT,0.,math.inf)
    assert rec.phase == "revoked" and t.last_measurements == []


@pytest.mark.skipif(native.object_obb_kernels is None,reason="native normal kernel unavailable")
def test_face_fit_reference_native_parity(monkeypatch):
    raw,scan = synthetic_face(1,1,1.5,5)
    native_fit = fit_face_samples(raw,scan,5,"left",CONTEXT,BASIS,POLICY)
    monkeypatch.setattr(native,"object_obb_kernels",None)
    reference_fit = fit_face_samples(raw,scan,5,"left",CONTEXT,BASIS,POLICY)
    assert len(native_fit) == len(reference_fit) == 1
    a,b = native_fit[0],reference_fit[0]
    assert (a.axis,a.side,a.points,a.patches) == (b.axis,b.side,b.points,b.patches)
    np.testing.assert_allclose(a.normal_local,b.normal_local,atol=1e-10)
    assert a.coordinate_world == pytest.approx(b.coordinate_world,abs=1e-10)


def test_noisy_reference_and_holdout_keep_conservative_error_budget():
    rec = LandmarkRecord(1,"bench",YAW,CONTEXT)
    # Entire correlated face offsets (not independent point perturbations).
    for c,(side,view,bias) in enumerate([(-1,-1.5,.035),(-1,0.,-.025),
                                       (1,-1.5,.020),(1,0.,-.040)],1):
        rec.observe([sample(0,side,view,c,shift=bias)],POLICY)
    ref = rec.references[0]
    assert abs(ref.midpoint-CENTER@BASIS[:,0]) < .03
    assert ref.sigma_m >= POLICY.uncertainty_floor_m+.06-1e-9
    errors = []
    for c,side in enumerate((-1,1),5):
        hs,_ = rec.observe([sample(0,side,1.5,c,shift=.07)],POLICY)
        errors.extend(h.residual_m for h in hs)
        assert abs(hs[0].residual_m) < hs[0].residual_sigma_m
    assert len(errors) == 2 and rec.phase == "review_ready"
    assert rec.record(POLICY)["localization_qualified"] is False


def test_reference_anchor_budget_and_graph_revocation():
    t = landmarks.LandmarkTracker(replace(POLICY,max_retained_anchors=256),context=CONTEXT)
    for i in range(3):
        t.entries[i] = LandmarkRecord(i,"bench",YAW,CONTEXT,
            basis_anchors=tuple(range(150*i,150*(i+1))),last_observed=float(i))
    t._prune()
    assert len(t.used_captures()) <= 256 and list(t.entries) == [2]
    assert t.revoke_all("graph_mismatch")
    assert t.entries[2].phase == "revoked" and not t.used_captures()
