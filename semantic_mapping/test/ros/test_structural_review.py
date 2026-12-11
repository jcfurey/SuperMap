"""Real wire observations can qualify a plane even when the OBB is provisional."""
import json

import numpy as np

from semantic_mapping.persistent_obb import ObbPhase
from semantic_mapping.types import ObjectStatus
from .test_landmark_review import world_face,face_message
from .test_external_object_observation import correction_message


def test_direct_external_plane_revisit_without_obb_and_graph_revocation(node_factory,tmp_path):
    node = node_factory("-p","external_observation_topic:=/external","-p","pose_correction_topic:=/correction",
        "-p","object_box_mode:=normal_obb","-p","landmark_review:=true","-p","structural_landmark_review:=true",
        "-p","obb_confirm_hits:=32","-p","voxel_size:=0.08","-p","bbox_trim_percentile:=0.0",
        "-p","ground_exclusion:=false","-p","use_geometric_consistency:=false","-p","use_2d_tracker:=false",
        "-p","use_semantic_fusion:=false","-p","min_geometry_hits:=1","-p","min_hits_to_confirm:=1",
        "-p","publish_rate_hz:=0.1")
    node._on_pose_correction(correction_message(1,[0.,0.]))
    m = node.pipeline.object_map
    m.capture_id = node._capture_registry.register(.8,0,np.eye(4))
    points,_ = world_face(0,1,0.)
    obj = m.spawn(np.array([50.,50.,260.,200.]),points,"bench",.99,.8)
    obj.status = ObjectStatus.ACTIVE;obj.geometry_hits = 3;obj.hits = 3
    assert obj.obb_state is None
    output = [];node.structural_review_pub.publish = lambda msg:output.append(json.loads(msg.data))
    # Registration/quality metadata is mandatory even with a trusted map.
    node._on_external_observation(face_message(1.,1,-1.5,quality=False))
    assert not node.pipeline._structural_tracker.entries
    for stamp,view in ((2.,-1.5),(3.,0.),(4.,1.5),(13.,1.5)):
        node._on_external_observation(face_message(stamp,1,view))
        assert node._last_result.detection_instance_ids == [obj.instance_id]
    assert obj.obb_state.phase == ObbPhase.PROVISIONAL
    assert not node.pipeline._landmark_tracker.entries  # no OBB midpoint reference
    tracker = node.pipeline._structural_tracker
    r = tracker.snapshot()["records"][0]
    assert r["phase"] == "review_ready",tracker.snapshot()
    assert len(r["planes"]) == 1
    plane = r["planes"][0]
    assert plane["reference_type"] == "structural_plane" and plane["geometry_qualified"]
    assert len(plane["heldout"]) == 1
    assert abs(plane["heldout"][0]["distance_residual_m"]) < .02
    assert len(plane["translation_observable_basis"]) == 1
    assert output[-1]["records"][0]["canonical_center_world"] is None
    assert len(output) == 5 and not output[-1]["witnesses_included"]
    assert "witnesses_local" not in output[-1]["records"][0]["planes"][0]["samples"][0]
    node._save_map(str(tmp_path))
    header = json.loads((tmp_path/"map.json").read_text())
    artifact = header["metadata"]["structural_landmark_review"]
    assert artifact["witnesses_included"]
    assert artifact["records"][0]["planes"][0]["samples"][0]["witnesses_local"]
    saved_anchors = {c["id"] for c in header["metadata"]["pose_provenance"]["captures"]}
    assert set(r["reference_anchors"]) <= saved_anchors
    before = obj.points_world.copy()
    node._on_pose_correction(correction_message(2,[.4,.4]))
    np.testing.assert_allclose(obj.points_world,before+[.4,0,0],atol=1e-9)
    kept = tracker.entries[obj.instance_id]
    assert not kept.revoked
    assert output[-1]["records"][0]["phase"] == "review_ready" and not output[-1]["measurements"]
    assert len(kept.planes[1].samples) == 2 and len(kept.planes[1].holdouts) == 1
    assert kept.planes[1].placement_generation == 1
    assert kept.planes[1].samples[0].graph_revision == 2
    assert kept.planes[1].samples[0].acquisition_graph_revision == 1
    node._restart_clock_epoch()
    assert not output[-1]["records"] and not output[-1]["context"]["graph_id"]


def test_untrusted_direct_plane_is_diagnostic_only(node_factory):
    node = node_factory("-p","external_observation_topic:=/external","-p","pose_correction_topic:=/correction",
        "-p","object_box_mode:=normal_obb","-p","landmark_review:=true","-p","structural_landmark_review:=true",
        "-p","voxel_size:=0.08","-p","ground_exclusion:=false","-p","min_geometry_hits:=3")
    node._on_pose_correction(correction_message(1,[0.,0.]))
    node._on_external_observation(face_message(1.,1,0.))
    t = node.pipeline._structural_tracker
    assert not t.entries and not t.used_captures()
    attempts = t.snapshot()["attempts"]
    assert len(attempts) == 1 and attempts[0]["reason"] == "geometry_untrusted"
    assert attempts[0]["diagnostic_planes"]
    assert attempts[0]["diagnostic_planes"][0]["witnesses_local"]
    compact = t.snapshot(compact=True)
    assert "witnesses_local" not in compact["attempts"][0]["diagnostic_planes"][0]
    replay = t.snapshot(compact=True,attempt_witnesses=True)
    assert replay["attempt_witnesses_included"]
    assert replay["attempts"][0]["diagnostic_planes"][0]["witnesses_local"]
    assert not replay["records"]
    assert all(not p["geometry_qualified"] and not p["localization_qualified"]
               for p in attempts[0]["diagnostic_planes"])
