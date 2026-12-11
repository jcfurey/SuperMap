"""Persistent OBB phases keep typed outputs current and history explicit."""
import json
import math

import numpy as np
from std_msgs.msg import Header
from visualization_msgs.msg import Marker

from semantic_mapping.types import ObjectStatus
from semantic_mapping.persistent_obb import ObbPhase, historical
from ..test_oriented_boxes import faces, axis_error
from .helpers import stamp_msg


def test_persistent_typed_current_and_historical_overlay(node_factory):
    node = node_factory("-p","object_box_mode:=normal_obb","-p","obb_show_history:=true","-p","voxel_size:=0.1")
    m = node.pipeline.object_map;m.capture_id = 10
    obj = m.spawn(np.array([0.,0.,60.,60.]),faces(.4,False),"car",.9,1.)
    obj.status = ObjectStatus.ACTIVE;obj.hits = obj.geometry_hits = max(3,m.min_geometry_hits)
    tracker = node.pipeline._obb_tracker
    markers = [];details = [];typed = [];aabbs = []
    node.obj_obb_pub.publish = markers.append
    node.obj_obb_details_pub.publish = lambda msg:details.append(json.loads(msg.data))
    node.obj_obb_typed_pub.publish = typed.append
    node.objects_pub.publish = aabbs.append
    hdr = Header(frame_id="map",stamp=stamp_msg(2.))
    bbox = obj.bbox3d.copy()
    tracker.update(m,1.,10)
    assert obj.obb_state.phase == ObbPhase.PROVISIONAL
    node._publish_persistent_oriented_boxes(hdr,[obj])
    assert not typed[-1].detections
    assert details[-1]["objects"][0]["status"] == "provisional"
    assert any(a.ns == "observed_obb" and a.action == Marker.ADD for a in markers[-1].markers)
    obj.geometry_stamp = 2.;obj.geometry_hits += 1
    tracker.update(m,2.,11)
    assert obj.obb_state.phase == ObbPhase.CURRENT
    node._publish_persistent_oriented_boxes(hdr,[obj])
    box = typed[-1].detections[0].bbox
    assert axis_error(2*math.atan2(box.center.orientation.z,box.center.orientation.w),.4) < .03
    assert details[-1]["objects"][0]["localization_qualified"] is False
    node._publish_objects(hdr,[obj])
    assert aabbs[-1].detections[0].bbox.center.orientation.w == 1.
    np.testing.assert_array_equal(obj.bbox3d,bbox)
    obj.status = ObjectStatus.DISAPPEARED
    obj.obb_state = historical(obj.obb_state,"disappeared")
    node._publish_persistent_oriented_boxes(hdr,[])
    assert not typed[-1].detections
    hist = next(a for a in markers[-1].markers if a.ns == "observed_obb")
    assert hist.action == Marker.ADD and abs(hist.color.r-hist.color.g) < 1e-6
    node.pipeline.clear_pose_provenance()
    node._publish_persistent_oriented_boxes(hdr,[])
    assert not typed[-1].detections
    assert details[-1]["objects"][0]["status"] == "unplaced"
    assert details[-1]["objects"][0]["observed_center"] is None
    assert {(a.ns,a.action) for a in markers[-1].markers} == {
        ("observed_obb",Marker.DELETE),("observed_centroid",Marker.DELETE)}
