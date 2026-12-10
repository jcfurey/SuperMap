"""One-sided plane and physical edge references: no invented centroid."""
from dataclasses import replace
import math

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
from .test_persistent_obb import mapper, spawn, confirm


STRUCT=StructuralPolicy()


def plane(view,capture,**kwargs):
    raw,scan=synthetic_face(0,1,view,capture,**kwargs)
    samples=fit_planes(raw,scan,capture,"left",CONTEXT,STRUCT,POLICY)
    assert len(samples)==1
    return samples[0]


def build_plane(r):
    for view,capture in [(-1.5,1),(0.,2)]:
        held,attempts=r.observe([plane(view,capture)],STRUCT,POLICY)
        assert not held
    assert r.planes[1].reference is not None
    return r.planes[1].reference


def test_one_sided_plane_freezes_without_opposed_face_or_centroid():
    r=StructuralObject(1,"building",CONTEXT)
    ref=build_plane(r)
    assert angle(ref.normal_world,BASIS[:,0])<1e-6
    assert ref.offset_world==pytest.approx(CENTER@BASIS[:,0]+DIMS[0]/2.,abs=1e-9)
    early,diag=r.observe([plane(1.5,3)],STRUCT,POLICY)
    assert not early and diag[0]["reason"]=="same_pass_holdout"
    late,diag=r.observe([plane(1.5,12)],STRUCT,POLICY)
    assert len(late)==1 and diag[0]["reason"]=="independent_revisit_agrees"
    assert r.planes[1].reference is ref # frozen prior
    assert abs(late[0][1].distance_residual_m)<1e-9
    rec=r.record(STRUCT,POLICY)
    assert rec["phase"]=="review_ready" and rec["geometry_qualified"]
    assert rec["canonical_center_world"] is None and not rec["localization_qualified"]
    p=rec["planes"][0]
    assert len(p["translation_observable_basis"])==1
    assert len(p["translation_nullspace_world"])==2
    assert not set(rec["reference_anchors"]).intersection(h["sample"]["capture_id"] for h in p["heldout"])
    assert not r.observe([plane(1.5,13)],STRUCT,POLICY)[0] # repeated viewpoint


def test_local_plane_independent_of_translation_prior_and_conflict_revokes():
    r=StructuralObject(1,"building",CONTEXT);build_plane(r)
    a=plane(1.5,12)
    b=plane(1.5,12,pose_shift=.40*BASIS[:,0])
    np.testing.assert_allclose(a.normal_local,b.normal_local,atol=1e-10)
    assert a.offset_local==pytest.approx(b.offset_local,abs=1e-10)
    held,diag=r.observe([b],STRUCT,POLICY)
    assert not held and diag[0]["reason"]=="heldout_plane_conflict"
    assert r.planes[1].revoked and not r.anchors()


def test_coplanar_but_disjoint_patch_does_not_validate_reference():
    r=StructuralObject(1,"building",CONTEXT);ref=build_plane(r)
    # Same orientation, different section of a wall.
    b=plane(1.5,12,pose_shift=4.*BASIS[:,1])
    assert patch_overlap(b.witnesses_world,ref.witnesses_world,ref.normal_world,STRUCT)==0.
    held,_=r.observe([b],STRUCT,POLICY)
    assert not held and len(r.planes)==2 and not r.planes[1].ready(POLICY)


def corner(view,capture):
    patches=[]
    for axis in (0,1):
        other=[i for i in range(3) if i!=axis]
        u,v=np.meshgrid(*[np.linspace(-DIMS[j]*.5,DIMS[j]*.5,23) for j in other])
        q=np.zeros((u.size,3));q[:,axis]=DIMS[axis]/2
        q[:,other[0]]=u.ravel();q[:,other[1]]=v.ravel()
        patches.append(q@BASIS.T+CENTER)
    points=np.vstack(patches)
    origin=CENTER+BASIS@np.array([4.+view,4.-view,.2])
    R=Rotation.from_euler("xyz",[.1,-.2,.23*view]).as_matrix()
    raw=(points-origin)@R
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=origin
    scan=LandmarkScan(capture*10**9,"lidar",0,T,raw,raw,np.zeros((1,1)),.05)
    fit=fit_planes(raw,scan,capture,"left",CONTEXT,STRUCT,POLICY)
    assert len(fit)==2
    return sorted(fit,key=lambda a:angle(a.normal_world,BASIS[:,0]))


def test_corner_requires_coobserved_nearby_patches_and_separate_revisit():
    r=StructuralObject(1,"building corner",CONTEXT)
    for view,capture in [(-1.2,1),(0.,2)]:
        samples=corner(view,capture)
        assert adjacent_edge(*samples,STRUCT) is not None
        held,_=r.observe(samples,STRUCT,POLICY)
        assert not held
    edges=review_edges(r.planes,STRUCT,POLICY)
    assert len(edges)==1 and edges[0]["phase"]=="reference_ready"
    held,_=r.observe(corner(1.2,12),STRUCT,POLICY)
    assert len(held)==2
    row=r.record(STRUCT,POLICY)
    assert len(row["edges"])==1 and row["edges"][0]["geometry_qualified"]
    edge=row["edges"][0]
    assert edge["canonical_center_world"] is None
    d=np.asarray(edge["direction_world"])
    assert abs(d[2])>.99
    expected=CENTER+BASIS@np.array([DIMS[0]/2,DIMS[1]/2,0.])
    point=np.asarray(edge["point_on_line_world"])
    diff=point-expected
    assert np.linalg.norm(diff-d*(diff@d))<.02
    basis=np.asarray(edge["translation_observable_basis"])
    np.testing.assert_allclose(basis@d,np.zeros(2),atol=1e-9)
    assert len(edge["heldout"])==1 and edge["heldout"][0]["line_residual_m"]<.02


def test_infinite_planes_without_measured_edge_do_not_form_corner():
    a,b=corner(0.,1)
    e=adjacent_edge(a,b,STRUCT)
    assert e
    point=np.asarray(e["point_on_line_local"]);d=np.asarray(e["direction_local"])
    p=np.asarray(a.witnesses_local);delta=p-point
    far=np.linalg.norm(delta-(delta@d)[:,None]*d,axis=1)>STRUCT.edge_gap_m+.1
    assert np.count_nonzero(far)>=3
    a2=replace(a,witnesses_local=tuple(tuple(v) for v in p[far]))
    assert adjacent_edge(a2,b,STRUCT) is None
    assert adjacent_edge(a,replace(b,capture_id=2),STRUCT) is None


def test_cross_plane_reference_capture_removes_prior_holdout_credit():
    r=StructuralObject(1,"building corner",CONTEXT)
    for view,capture in [(-1.2,1),(0.,2)]:
        a,b=corner(view,capture);r.observe([a],STRUCT,POLICY)
    a,b=corner(1.2,12);r.observe([a,b],STRUCT,POLICY)
    assert r.planes[1].holdouts
    _,b=corner(-1.2,13);r.observe([b],STRUCT,POLICY)
    assert r.planes[2].reference is not None and not r.planes[1].holdouts


def test_geometry_gate_does_not_require_confirmed_obb_and_corrects_review_only(tmp_path):
    from semantic_mapping.structural_landmarks import _eligible
    p=mapper();p.enable_landmark_review(POLICY);p.enable_structural_review(STRUCT)
    obj=spawn(p,label="building");obj.label_belief={"building":1.}
    # Trusted measured point identity, but no OBB yet.
    assert obj.obb_state is None
    assert _eligible(obj,p.object_map,POLICY) is None
    r=StructuralObject(obj.instance_id,"building",CONTEXT);build_plane(r)
    p._structural_tracker.entries[obj.instance_id]=r
    assert 1 in p.used_captures() and 1 not in p.used_captures(include_landmarks=False)
    assert not p.apply_pose_corrections({},obb_context=ObbContext("map","graph",2),landmark_invalid_anchors={1})
    assert p._landmark_correction_changed and r.revoked and not r.anchors()
    p.save(tmp_path/"map")
    h=p.load(tmp_path/"map",resume=False)
    assert h["metadata"]["structural_landmark_review"]["records"][0]["phase"]=="revoked"
    assert not p._structural_tracker.entries


@pytest.mark.skipif(native.object_obb_kernels is None,reason="native normal kernel unavailable")
def test_native_reference_plane_parity(monkeypatch):
    a=corner(0.,1)
    monkeypatch.setattr(native,"object_obb_kernels",None)
    b=corner(0.,1)
    assert len(a)==len(b)==2
    for x,y in zip(a,b):
        np.testing.assert_allclose(x.normal_local,y.normal_local,atol=1e-9)
        assert x.offset_local==pytest.approx(y.offset_local,abs=1e-9)
