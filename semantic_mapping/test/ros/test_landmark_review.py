"""Opt-in O4 raw source scan -> review output, never an estimator input."""
import json

import numpy as np
from geometry_msgs.msg import Transform
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CompressedImage
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import Header
from supermap_msgs.msg import ObjectObservation

from semantic_mapping.dense_cloud_io import annotations_to_msg
from semantic_mapping.persistent_obb import ObbPhase
from semantic_mapping.types import CameraIntrinsics, Detection2D, ObjectStatus
from ..test_landmarks import synthetic_face, CENTER
from .helpers import camera_info, stamp_msg
from .test_external_object_observation import correction_message


def transform(pose):
    msg = Transform()
    msg.translation.x,msg.translation.y,msg.translation.z = map(float,pose[:3,3])
    msg.rotation.x,msg.rotation.y,msg.rotation.z,msg.rotation.w = map(float,
        Rotation.from_matrix(pose[:3,:3]).as_quat())
    return msg


def world_face(axis,side,view):
    raw,scan = synthetic_face(axis,side,view,1)
    pose = scan.T_world_from_cloud
    return raw@pose[:3,:3].T+pose[:3,3],pose[:3,3]


def face_message(stamp,side,view,quality=True):
    world,origin = world_face(0,side,view)
    forward = CENTER-origin;forward /= np.linalg.norm(forward)
    right = np.cross(forward,[0.,0.,1.]);right /= np.linalg.norm(right)
    down = np.cross(forward,right)
    T = np.eye(4);T[:3,:3] = np.column_stack([right,down,forward]);T[:3,3] = origin
    raw = (world-origin)@T[:3,:3]
    intr = CameraIntrinsics(300.,300.,160.,120.,320,240)
    pixel = np.rint((raw@intr.K.T)[:,:2]/raw[:,2,None]).astype(int)
    xmin,ymin = pixel.min(axis=0)-4;xmax,ymax = pixel.max(axis=0)+5
    mask = np.zeros((intr.height,intr.width),dtype=bool);mask[ymin:ymax,xmin:xmax] = True
    d = Detection2D(np.array([xmin,ymin,xmax,ymax],float),"bench",.99,mask=mask)
    header = Header(stamp=stamp_msg(stamp),frame_id="left")
    info = camera_info(intr,header);info.r = [1.,0.,0.,0.,1.,0.,0.,0.,1.]
    ann = annotations_to_msg(header,info,[d],"test")
    ann.has_world_from_camera = True;ann.world_frame = "map";ann.world_from_camera = transform(T)
    cloud = pc2.create_cloud_xyz32(Header(stamp=stamp_msg(stamp),frame_id="lidar"),raw)
    identity = Transform();identity.rotation.w = 1.
    return ObjectObservation(cloud=cloud,world_frame="map",world_from_cloud=transform(T),
        camera=ann,image=CompressedImage(header=header),camera_weight=1.,
        appearance_allowed=False,detections_evaluated=True,odometry_frame="odom",
        world_from_odometry=identity,has_scan_quality=quality,registration_consistent=True,
        sensor_motion_bound=.05)


def test_external_qualified_measurements_and_revoke_on_correction(node_factory,tmp_path):
    node = node_factory("-p","external_observation_topic:=/external","-p","pose_correction_topic:=/correction",
        "-p","object_box_mode:=normal_obb","-p","landmark_review:=true",
        "-p","voxel_size:=0.08","-p","bbox_trim_percentile:=0.0","-p","ground_exclusion:=false",
        "-p","use_geometric_consistency:=false","-p","use_2d_tracker:=false",
        "-p","use_semantic_fusion:=false","-p","min_geometry_hits:=1","-p","min_hits_to_confirm:=1",
        "-p","publish_rate_hz:=0.1")
    node._on_pose_correction(correction_message(1,[0.,0.]))
    mapper = node.pipeline.object_map
    # O3 has already mapped the object. These earlier points provide ONLY
    # the immutable axis/ROI seed; O4 must independently measure the faces.
    points = np.vstack([world_face(axis,side,0.)[0] for axis in range(3) for side in (-1,1)])
    mapper.capture_id = node._capture_registry.register(.8,0,np.eye(4))
    obj = mapper.spawn(np.array([50.,50.,260.,200.]),points,"bench",.99,.8)
    obj.status = ObjectStatus.ACTIVE;obj.geometry_hits = 3;obj.hits = 3
    node.pipeline._obb_tracker.update(mapper,.8,mapper.capture_id)
    obj.geometry_stamp = .9
    node.pipeline._obb_tracker.update(mapper,.9,node._capture_registry.register(.9,0,np.eye(4)))
    assert obj.obb_state.phase == ObbPhase.CURRENT
    output = [];node.landmark_review_pub.publish = lambda m:output.append(json.loads(m.data))
    node._on_external_observation(face_message(1.,-1,-1.5,quality=False))
    assert not node.pipeline._landmark_tracker.entries
    for i,(side,view) in enumerate([(-1,-1.5),(-1,0.),(1,-1.5),(1,0.),(-1,1.5),(1,1.5)],2):
        node._on_external_observation(face_message(float(i),side,view))
        assert node._last_result.detection_instance_ids == [obj.instance_id]
    tracker = node.pipeline._landmark_tracker
    row = tracker.snapshot()["records"][0]
    assert row["phase"] == "review_ready",tracker.snapshot()
    assert len(row["observable_axes"]) == 1 and row["center_world"] is None
    assert all(abs(h["residual_m"]) < .02 for h in row["heldout"])
    # Exact msg header and source frame survive; never camera pixel lifting.
    assert row["heldout"][-1]["sample"]["cloud_frame"] == "lidar"
    assert row["heldout"][-1]["sample"]["stamp_ns"] in (6*10**9,7*10**9)
    assert len(output) == 7  # every capture despite the map marker rate limit
    assert output[-1]["localization_qualified"] is False
    node._save_map(str(tmp_path))
    header = json.loads((tmp_path/"map.json").read_text())
    assert header["metadata"]["landmark_review"]["records"][0]["phase"] == "review_ready"
    before = obj.points_world.copy()
    node._on_pose_correction(correction_message(2,[.4,.4]))
    np.testing.assert_allclose(obj.points_world,before+[.4,0.,0.],atol=1e-9)
    assert tracker.entries[obj.instance_id].phase == "revoked"
    assert output[-1]["records"][0]["geometry_qualified"] is False
    assert not output[-1]["measurements"]
    node._restart_clock_epoch()
    assert output[-1]["records"] == [] and not output[-1]["context"]["graph_id"]
