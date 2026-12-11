"""ROS OBB shadow output is additive and never replaces the authoritative box."""
import json
import math

import numpy as np
from std_msgs.msg import Header
from visualization_msgs.msg import Marker

from semantic_mapping.types import ObjectStatus
from ..test_oriented_boxes import faces, axis_error
from .helpers import stamp_msg


def test_shadow_wireframe_and_observed_center_do_not_change_aabb(node_factory):
    node = node_factory("-p","object_box_mode:=normal_obb_shadow","-p","voxel_size:=0.1")
    m = node.pipeline.object_map
    m.capture_id = 10
    obj = m.spawn(np.array([0.,0.,60.,60.]),faces(.42,False),"car",.9,1.)
    obj.status = ObjectStatus.ACTIVE
    obj.geometry_hits = max(3,m.min_geometry_hits)
    obj.hits = 4
    before = obj.bbox3d.copy()
    points = obj.points_world.copy()
    markers,details,typed = [],[],[]
    node.obj_obb_pub.publish = markers.append
    node.obj_obb_details_pub.publish = lambda msg:details.append(json.loads(msg.data))
    node.objects_pub.publish = typed.append
    hdr = Header(frame_id="map",stamp=stamp_msg(1.))
    node._publish_oriented_boxes(hdr,[obj])
    ids = [m for m in markers[-1].markers if m.action == Marker.ADD]
    box = next(m for m in ids if m.ns == "observed_obb")
    center = next(m for m in ids if m.ns == "observed_centroid")
    assert box.header.frame_id == "map" and len(box.points) == 24 and box.type == Marker.LINE_LIST
    yaw = 2.*math.atan2(box.pose.orientation.z,box.pose.orientation.w)
    assert axis_error(yaw,.42) < .03 and center.pose.position == box.pose.position
    item = details[-1]["objects"][0]
    assert item["status"] == "valid" and item["localization_qualified"] is False
    assert item["capture_count"] == 1
    node._publish_objects(hdr,[obj])
    assert typed[-1].detections[0].bbox.center.orientation.w == 1.
    np.testing.assert_array_equal(obj.bbox3d,before)
    np.testing.assert_array_equal(obj.points_world,points)
    # Losing reliable geometry deletes the prior shadow markers instead
    # of leaving a stale oriented body while the historical AABB remains.
    obj.points_world = np.zeros((0,3))
    node._publish_oriented_boxes(hdr,[obj])
    assert {(m.ns,m.id) for m in markers[-1].markers if m.action == Marker.DELETE} == {
        ("observed_obb",obj.instance_id),("observed_centroid",obj.instance_id)}
    assert details[-1]["objects"] == []
    node._publish_marker_reset()
    assert markers[-1].markers[0].action == Marker.DELETEALL


def test_reference_default_has_no_shadow_publishers(node_factory):
    node = node_factory()
    assert node._obb_cache is None and node.obj_obb_pub is None and node.obj_obb_details_pub is None
