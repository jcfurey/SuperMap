"""O3 orientation confirmation, immutable generations and anchored corrections."""
import json
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from semantic_mapping import object_records
from semantic_mapping.oriented_boxes import ObbPolicy, bounds_at_yaw
from semantic_mapping.persistent_obb import (
    ObbContext, ObbPhase, ObbTemporalPolicy, axis_difference, state_from_record, state_record,
)
from semantic_mapping.pipeline import PipelineConfig, SemanticMappingPipeline
from semantic_mapping.types import ObjectStatus
from .test_oriented_boxes import faces


def mapper():
    p = SemanticMappingPipeline(PipelineConfig(voxel_size=.1,min_geometry_voxels=3,min_geometry_hits=1,
                                            bbox_trim_percentile=0.))
    p.enable_persistent_obb(ObbPolicy(),ObbTemporalPolicy(),ObbContext("map","graph",1))
    return p


def spawn(p,yaw=.30,capture=10,origin=(4.,-2.,.3),label="car"):
    m = p.object_map;m.capture_id = capture
    obj = m.spawn(np.array([0.,0.,50.,50.]),faces(yaw,False,origin),label,.9,1.)
    obj.status = ObjectStatus.ACTIVE
    return obj


def observe(p,obj,stamp,capture):
    obj.geometry_stamp = stamp
    obj.geometry_hits += 1
    p._obb_tracker.update(p.object_map,stamp,capture)
    return obj.obb_state


def confirm(p,obj):
    assert observe(p,obj,1.,10).phase == ObbPhase.PROVISIONAL
    assert observe(p,obj,2.,11).phase == ObbPhase.CURRENT
    return obj.obb_state


def change_face(obj,yaw,origin=(4.,-2.,.3),capture=12):
    pts = faces(yaw,False,origin)
    # Keep all arrays aligned for a controlled measured geometry replacement.
    obj.points_world = pts
    obj.point_log_odds = np.zeros(len(pts))
    obj.point_membership = np.zeros(len(pts))
    obj.point_support = np.zeros(0)
    obj.point_capture = np.full(len(pts),capture,np.int64)


def test_independent_confirmation_and_deadband_refits_measured_bounds():
    p = mapper();obj = spawn(p)
    a = observe(p,obj,1.,10)
    assert a.phase == ObbPhase.PROVISIONAL and a.pending_hits == 1
    p._obb_tracker.update(p.object_map,1.,10)
    p._obb_tracker.update(p.object_map,1.5,11)
    assert obj.obb_state.pending_hits == 1
    # A different timestamp reusing a capture cannot confirm.
    observe(p,obj,1.6,10)
    assert obj.obb_state.pending_hits == 1
    b = observe(p,obj,2.,11)
    assert b.phase == ObbPhase.CURRENT and b.candidate is None
    yaw = b.estimate.yaw
    change_face(obj,.30+math.radians(1.),capture=12)
    c = observe(p,obj,3.,12)
    assert c.phase == ObbPhase.CURRENT and c.estimate.orientation_held
    assert axis_difference(c.estimate.yaw,yaw) < 1e-10
    assert axis_difference(c.estimate.raw_yaw,yaw) > math.radians(.5)
    center,dims = bounds_at_yaw(obj.points_world,.1,0.,yaw)
    np.testing.assert_allclose(c.estimate.center,center,atol=1e-10)
    np.testing.assert_allclose(c.estimate.dimensions,dims,atol=1e-10)
    assert c.generation > b.generation and b.estimate.center != c.estimate.center


def test_large_direction_change_reconfirmation_and_invalid_state():
    p = mapper();obj = spawn(p);old = confirm(p,obj)
    change_face(obj,.75,capture=12)
    a = observe(p,obj,3.,12)
    assert a.phase == ObbPhase.PROVISIONAL and a.pending_hits == 1
    assert a.estimate == old.estimate
    p._obb_tracker.update(p.object_map,3.2,13)
    assert obj.obb_state.pending_hits == 1
    b = observe(p,obj,4.,13)
    assert b.phase == ObbPhase.CURRENT and axis_difference(b.estimate.yaw,.75) < .01
    obj.points_world = np.column_stack([np.linspace(-1,1,30),np.zeros(30),np.zeros(30)])
    obj.point_capture = np.full(30,14,np.int64)
    c = observe(p,obj,5.,14)
    assert c.phase == ObbPhase.HISTORICAL and c.estimate == b.estimate
    assert c.candidate is None
    obj.status = ObjectStatus.DISAPPEARED
    p.object_map.compact_disappeared(grace_period_frames=0)
    p._obb_tracker.update(p.object_map,6.,15)
    assert obj.obb_state.phase == ObbPhase.HISTORICAL
    assert len(obj.points_world) == 0 and 12 in p.used_captures()


def test_dynamic_body_does_not_hold_old_orientation():
    p = mapper();m = p.object_map
    m.dynamic_geometry_labels = {"person"}
    obj = spawn(p,label="person")
    a = observe(p,obj,1.,10)
    assert a.phase == ObbPhase.CURRENT
    change_face(obj,.8,origin=(6.,0.,.3),capture=11)
    b = observe(p,obj,2.,11)
    assert b.phase == ObbPhase.CURRENT and not b.estimate.orientation_held
    assert axis_difference(b.estimate.yaw,.8) < .01
    assert np.linalg.norm(np.array(b.estimate.center)-a.estimate.center) > 1.
    p._obb_tracker.update(m,2.1,12)
    assert obj.obb_state.phase == ObbPhase.RETAINED


def test_graph_refit_and_coherent_historical_full_pose():
    p = mapper();obj = spawn(p);old = confirm(p,obj)
    delta = np.eye(4);delta[:3,:3] = Rotation.from_euler("z",.4).as_matrix()
    delta[:3,3] = [2.,-.5,.2]
    assert p.apply_pose_corrections({10:delta},obb_context=ObbContext("map","graph",2))
    current = obj.obb_state
    assert current.phase == ObbPhase.CURRENT and current.last_event_stamp == old.last_event_stamp
    assert axis_difference(current.estimate.yaw,old.estimate.yaw+.4) < 1e-8
    np.testing.assert_allclose(current.estimate.center,delta[:3,:3]@old.estimate.center+delta[:3,3],atol=1e-8)
    assert current.estimate.context.graph_revision == 2
    obj.status = ObjectStatus.DISAPPEARED
    p.object_map.compact_disappeared(grace_period_frames=0)
    base = obj.obb_state.estimate
    assert 10 in p.used_captures() and len(obj.points_world) == 0
    tilt = np.eye(4);tilt[:3,:3] = Rotation.from_euler("x",.23).as_matrix()
    tilt[:3,3] = [.2,0.,.4]
    p.apply_pose_corrections({10:tilt},obb_context=ObbContext("map","graph",3))
    after = obj.obb_state
    assert after.phase == ObbPhase.HISTORICAL and after.placement_valid and after.estimate.yaw is None
    np.testing.assert_allclose(after.estimate.center,tilt[:3,:3]@base.center+tilt[:3,3],atol=1e-9)
    np.testing.assert_array_equal(after.estimate.dimensions,base.dimensions)
    np.testing.assert_allclose(Rotation.from_quat(after.estimate.quaternion).as_matrix(),
        tilt[:3,:3]@Rotation.from_quat(base.quaternion).as_matrix(),atol=1e-9)
    p.apply_pose_corrections({10:np.linalg.inv(tilt)},obb_context=ObbContext("map","graph",4))
    np.testing.assert_allclose(obj.obb_state.estimate.center,base.center,atol=1e-9)
    np.testing.assert_array_equal(obj.obb_state.estimate.dimensions,base.dimensions)


def test_nonuniform_historical_correction_and_epoch_reset():
    p = mapper();obj = spawn(p)
    obj.point_capture[len(obj.points_world)//2:] = 11
    old = confirm(p,obj)
    assert old.estimate.anchors == (10,11)
    obj.status = ObjectStatus.DISAPPEARED
    p.object_map.compact_disappeared(grace_period_frames=0)
    d = np.eye(4);d[0,3] = 2.
    p.apply_pose_corrections({11:d},obb_context=ObbContext("map","graph",2))
    s = obj.obb_state
    assert s.phase == ObbPhase.UNPLACED and not s.placement_valid
    assert s.estimate.center == old.estimate.center
    assert s.estimate.anchors == ()
    p.clear_pose_provenance()
    assert obj.obb_state.phase == ObbPhase.UNPLACED and obj.obb_state.last_event_stamp is None


def test_staged_correction_error_leaves_states_and_records_untouched(monkeypatch):
    p = mapper();a = spawn(p);b = spawn(p,origin=(8.,3.,.4))
    observe(p,a,1.,10);observe(p,b,1.,10)
    observe(p,a,2.,11);observe(p,b,2.,11)
    before = [(obj.obb_state,obj.points_world.copy()) for obj in (a,b)]
    stage = object_records.stage_points

    def fail(obj,points):
        if obj is b:
            raise RuntimeError("injected stage failure")
        return stage(obj,points)
    monkeypatch.setattr(object_records,"stage_points",fail)
    d = np.eye(4);d[0,3] = 1.
    with pytest.raises(RuntimeError):
        p.apply_pose_corrections({10:d},obb_context=ObbContext("map","graph",2))
    for obj,(state,points) in zip((a,b),before):
        assert obj.obb_state is state
        np.testing.assert_array_equal(obj.points_world,points)


def test_persistence_roundtrip_resume_and_malformed_transaction(tmp_path):
    p = mapper();obj = spawn(p);state = confirm(p,obj)
    assert state_from_record(json.loads(json.dumps(state_record(state)))) == state
    p.save(tmp_path/"map",metadata={"world_frame":"map"})
    q = mapper();q.load(tmp_path/"map",resume=False)
    assert q.object_map.objects[1].obb_state == state
    q.load(tmp_path/"map",resume=True)
    assert q.object_map.objects[1].obb_state.phase == ObbPhase.HISTORICAL
    before = q.object_map.objects
    path = tmp_path/"map"/"map.json"
    header = json.loads(path.read_text())
    header["instances"][0]["obb_state"]["estimate"]["quaternion"] = [0.,0.,0.,0.]
    path.write_text(json.dumps(header))
    with pytest.raises(ValueError):
        q.load(tmp_path/"map",resume=False)
    assert q.object_map.objects is before
    # Legacy records remain readable and do not acquire orientation.
    header["instances"][0].pop("obb_state");path.write_text(json.dumps(header))
    q.load(tmp_path/"map",resume=False)
    assert q.object_map.objects[1].obb_state is None


def test_merge_and_relocated_body_revoke_current_orientation():
    p = mapper();a = spawn(p);b = spawn(p,.65,origin=(4.2,-2.,.3))
    observe(p,a,1.,10);observe(p,b,1.,10)
    observe(p,a,2.,11);observe(p,b,2.,11)
    old = a.obb_state
    p.object_map._merge_into(a,b)
    assert a.obb_state.phase == ObbPhase.HISTORICAL and a.obb_state.generation > old.generation
    assert a.obb_state.candidate is None
    c = spawn(p,.8,origin=(8.,2.,.3),capture=13)
    p.object_map._absorb_relocated(a,c)
    assert a.obb_state.phase == ObbPhase.HISTORICAL and a.obb_state.reason == "relocated_body"


def test_unplaced_history_requires_fresh_geometry_before_candidate():
    p = mapper();obj = spawn(p);confirm(p,obj)
    p.clear_pose_provenance()
    before = obj.obb_state
    assert before.phase == ObbPhase.UNPLACED
    p._obb_tracker.update(p.object_map,3.,12)
    assert obj.obb_state is before
    change_face(obj,.3,capture=13)
    assert observe(p,obj,4.,13).phase == ObbPhase.PROVISIONAL
    assert observe(p,obj,5.,14).phase == ObbPhase.CURRENT


def test_empty_graph_epoch_change_cannot_relabel_cached_geometry():
    p = mapper();obj = spawn(p);confirm(p,obj)
    assert not p.apply_pose_corrections({},obb_context=ObbContext("map","different",1))
    assert p._obb_correction_changed and obj.obb_state.phase == ObbPhase.UNPLACED
    p._obb_tracker.update(p.object_map,2.,11)
    assert obj.obb_state.phase == ObbPhase.UNPLACED
    change_face(obj,.3,capture=12)
    assert observe(p,obj,3.,12).phase == ObbPhase.PROVISIONAL
    # Old historical estimate is unplaced, and must not invalidate a
    # provisional estimate in the new graph when that graph advances.
    p.apply_pose_corrections({},obb_context=ObbContext("map","different",2))
    assert obj.obb_state.pending_hits == 1
    assert observe(p,obj,4.,13).phase == ObbPhase.CURRENT
    assert obj.obb_state.estimate.context.graph_id == "different"
