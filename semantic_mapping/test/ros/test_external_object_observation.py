"""The typed external path consumes exact registered data, not a second detector."""
import numpy as np
from geometry_msgs.msg import Transform
from sensor_msgs.msg import CompressedImage
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import Header
from supermap_msgs.msg import ObjectObservation

from semantic_mapping.dense_cloud_io import annotations_to_msg
from semantic_mapping.geometry_utils import back_project_depth, transform_points
from ..test_camera_tracklets import observation
from .helpers import camera_info, stamp_msg


def message(stamp, stream, translation=0.):
    obs = observation(stamp, stream, translation)
    header = Header(stamp=stamp_msg(stamp), frame_id=stream)
    info = camera_info(obs.intrinsics, header)
    info.r = [1., 0., 0., 0., 1., 0., 0., 0., 1.]
    ann = annotations_to_msg(header, info, obs.detections, "test")
    pose = Transform()
    pose.rotation.w = 1.
    pose.translation.x = translation
    ann.world_frame = "map"
    ann.has_world_from_camera = True
    ann.world_from_camera = pose
    points = transform_points(obs.pose.T_world_from_frame, back_project_depth(obs.intrinsics.K, obs.depth))
    cloud = pc2.create_cloud_xyz32(Header(stamp=stamp_msg(stamp), frame_id="map"), points)
    identity = Transform()
    identity.rotation.w = 1.
    return ObjectObservation(cloud=cloud, world_frame="map", world_from_cloud=identity,
                             camera=ann, image=CompressedImage(header=header),
                             camera_weight=1., appearance_allowed=False, detections_evaluated=True,
                             camera_track_ids=[11])


def test_external_observations_validate_and_keep_world_id(node_factory):
    node = node_factory("-p", "external_observation_topic:=/external",
                        "-p", "ground_exclusion:=false")
    assert node.detector is None and node._detector_thread is None
    a = message(1., "left")
    b = message(1.2, "right", .6)
    node._on_external_observation(a)
    assert node._last_result.detection_instance_ids == [1]
    node._on_external_observation(b)
    assert node._last_result.detection_instance_ids == [1]
    assert len(node._last_result.objects) == 1
    assert len(node.pipeline._camera_tracks) == 2
    node._on_external_observation(b)
    assert node._counters["out_of_order"] == 1
    bad = message(1.4, "rear")
    bad.world_from_cloud.rotation.w = 0.
    node._on_external_observation(bad)
    assert node._counters["invalid_input"] == 1
    assert node._last_result.stamp == 1.2
    bad = message(1.4, "rear")
    bad.camera_track_ids = [1, 2]
    node._on_external_observation(bad)
    assert node._counters["invalid_input"] == 2
    assert node._last_result.stamp == 1.2


def correction_message(revision, translations):
    from supermap_msgs.msg import KeyframeCorrection, PoseGraphCorrection
    def entry(stamp, x):
        t = Transform()
        t.rotation.w = 1.
        t.translation.x = x
        return KeyframeCorrection(session=0, stamp=stamp_msg(stamp), map_from_odometry=t)
    return PoseGraphCorrection(header=Header(stamp=stamp_msg(3.), frame_id="map"),
        odometry_frame="odom", revision=revision, sessions=[0], session_starts=[stamp_msg(.5)],
        keyframes=[entry(1., translations[0]), entry(2., translations[1])])


def test_object_node_applies_historical_revision_and_keeps_global_id(node_factory):
    node = node_factory("-p", "external_observation_topic:=/external",
                        "-p", "pose_correction_topic:=/corrections",
                        "-p", "ground_exclusion:=false")
    node._on_pose_correction(correction_message(1, [0., 0.]))
    for stamp, stream, translation in ((1., "left", 0.), (1.2, "right", .6)):
        msg = message(stamp, stream, translation)
        msg.odometry_frame = "odom"
        msg.world_from_odometry.rotation.w = 1.
        node._on_external_observation(msg)
    obj = node.pipeline.object_map.objects[1]
    before = obj.points_world.copy()
    hits = obj.hits
    update = correction_message(2, [4., 4.])
    node._on_pose_correction(update)
    np.testing.assert_allclose(obj.points_world, before + [4, 0, 0])
    assert obj.hits == hits
    assert node._pose_graph_rebuilds == 1
    node._on_pose_correction(update)
    np.testing.assert_allclose(obj.points_world, before + [4, 0, 0])
    msg = message(1.4, "left")
    msg.odometry_frame = "odom"
    msg.world_from_odometry.rotation.w = 1.
    node._on_external_observation(msg)
    assert node._last_result.detection_instance_ids == [1]
    assert obj.hits == hits + 1
