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


def correction_message(revision, translations, graph_id="test-graph"):
    from supermap_msgs.msg import KeyframeCorrection, PoseGraphCorrection

    def entry(stamp, x):
        t = Transform()
        t.rotation.w = 1.
        t.translation.x = x
        return KeyframeCorrection(session=0, stamp=stamp_msg(stamp), map_from_odometry=t)
    return PoseGraphCorrection(header=Header(stamp=stamp_msg(3.), frame_id="map"),
        odometry_frame="odom", graph_id=graph_id, revision=revision, sessions=[0], session_starts=[stamp_msg(.5)],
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


def test_saved_graph_resumes_only_its_original_capture_corrections(node_factory, tmp_path):
    args = ("-p", "external_observation_topic:=/external",
            "-p", "pose_correction_topic:=/corrections", "-p", "ground_exclusion:=false")
    node = node_factory(*args)
    node._on_pose_correction(correction_message(1, [0., 0.]))
    for stamp in (1., 1.2):
        msg = message(stamp, "left")
        msg.odometry_frame = "odom"
        msg.world_from_odometry.rotation.w = 1.
        node._on_external_observation(msg)
    before = node.pipeline.object_map.objects[1].points_world.copy()
    node._on_pose_correction(correction_message(2, [2., 2.]))
    node._save_map(str(tmp_path))
    restored = node_factory(*args)
    restored._load_map(str(tmp_path))
    obj = restored.pipeline.object_map.objects[1]
    np.testing.assert_allclose(obj.points_world, before + [2., 0., 0.])
    saved_obj = node.pipeline.object_map.objects[1]
    np.testing.assert_array_equal(obj.point_capture, saved_obj.point_capture)
    assert obj.box_capture == saved_obj.box_capture
    assert obj.trajectory_capture == saved_obj.trajectory_capture
    assert restored._pending_pose_provenance is not None
    restored._on_pose_correction(correction_message(3, [40., 40.], graph_id="unrelated-graph"))
    assert restored._pending_pose_provenance is not None
    np.testing.assert_allclose(obj.points_world, before + [2., 0., 0.])
    # Older retained revision must not undo saved corrections.
    restored._on_pose_correction(correction_message(1, [0., 0.]))
    assert restored._pending_pose_provenance is not None
    np.testing.assert_allclose(obj.points_world, before + [2., 0., 0.])
    latest = correction_message(3, [5., 5.])
    restored._on_pose_correction(latest)
    assert restored._pending_pose_provenance is None
    np.testing.assert_allclose(obj.points_world, before + [5., 0., 0.])
    restored._on_pose_correction(latest)
    np.testing.assert_allclose(obj.points_world, before + [5., 0., 0.])
    assert restored._capture_registry.next_id == node._capture_registry.next_id

    # Loading an incompatible snapshot into an already bound map is transactional.
    import pytest
    unrelated = node_factory(*args)
    unrelated._on_pose_correction(correction_message(1, [0., 0.], graph_id="unrelated-graph"))
    msg = message(1., "left")
    msg.odometry_frame = "odom"
    msg.world_from_odometry.rotation.w = 1.
    unrelated._on_external_observation(msg)
    existing = unrelated.pipeline.object_map.objects[1]
    with pytest.raises(ValueError, match="different pose graph"):
        unrelated._load_map(str(tmp_path))
    assert unrelated.pipeline.object_map.objects[1] is existing


def test_unlocalized_history_not_published_as_current_box(node_factory):
    from semantic_mapping.types import ObjectStatus
    node = node_factory("-p", "external_observation_topic:=/external",
                        "-p", "ground_exclusion:=false")
    for stamp in (1., 1.2):
        node._on_external_observation(message(stamp, "left"))
    result = node._last_result
    obj = result.objects[0]
    obj.status = ObjectStatus.UNLOCALIZED
    obj.points_world = np.zeros((0, 3))
    result.scene_graph = node.pipeline.build_graph()
    assert obj.instance_id in result.scene_graph.node_ids
    node._include_history = False
    assert node._displayed_objects(result) == []
    node._include_history = True
    assert node._displayed_objects(result) == [obj]


def test_qualified_capture_waits_for_matching_registration_and_session(node_factory):
    node = node_factory("-p", "external_observation_topic:=/external",
                        "-p", "pose_correction_topic:=/corrections",
                        "-p", "ground_exclusion:=false")
    node._on_pose_correction(correction_message(1, [0., 0.]))
    msg = message(2., "left")
    msg.odometry_frame = "odom"
    msg.world_from_odometry.rotation.w = 1.
    msg.has_scan_quality = True
    msg.registration_consistent = False
    msg.sensor_motion_bound = .5
    node._on_external_observation(msg)
    assert not node.pipeline.object_map.objects
    assert node._counters["captures_waiting_for_registration"] == 1
    msg.registration_consistent = True
    msg.sensor_motion_bound = -1.
    node._on_external_observation(msg)
    assert not node.pipeline.object_map.objects
    msg.sensor_motion_bound = .5
    msg.odometry_session = 1  # LIO has restarted; graph still has only epoch 0.
    node._on_external_observation(msg)
    assert not node.pipeline.object_map.objects
    assert node._counters["captures_waiting_for_registration"] == 3
    # Once the graph knows and places that actual epoch, same capture is valid.
    updated = correction_message(2, [0., 2.])
    updated.sessions = [0, 1]
    updated.session_starts = [stamp_msg(.5), stamp_msg(1.5)]
    updated.keyframes[1].session = 1
    node._on_pose_correction(updated)
    node._on_external_observation(msg)
    assert node._last_result.detection_instance_ids == [1]
    assert next(iter(node._capture_registry.captures.values())).session == 1


def test_external_depth_workspace_owned_by_configure_and_cleanup(node_factory, monkeypatch):
    import pytest
    from rclpy.lifecycle import TransitionCallbackReturn
    from semantic_mapping import native
    if not hasattr(native.kernels, "CpuObjectDepthWorkspace"):
        pytest.skip("native depth workspace unavailable")
    monkeypatch.setattr(native, "object_depth_backend", "cpu")
    monkeypatch.setattr(native, "object_depth_kernels", native.kernels)
    node = node_factory("-p", "external_observation_topic:=/external")
    first = node._object_depth_workspace
    assert isinstance(first, native.kernels.CpuObjectDepthWorkspace)
    node._on_external_observation(message(1., "left"))
    assert node._external_depth_native_timing["projected"] > 0
    assert node.trigger_deactivate() == TransitionCallbackReturn.SUCCESS
    assert node.trigger_cleanup() == TransitionCallbackReturn.SUCCESS
    assert node._object_depth_workspace is None
    assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
    assert node._object_depth_workspace is not first
    assert node._external_depth_native_timing is None
    assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS


def test_explicit_unavailable_depth_backend_fails_configuration(node_factory, monkeypatch):
    import pytest
    from rclpy.lifecycle import TransitionCallbackReturn
    from semantic_mapping import native
    if native.kernels is None:
        pytest.skip("global reference mode disables optional backends")
    monkeypatch.setattr(native, "object_depth_backend", "cuda")
    monkeypatch.setattr(native, "object_depth_kernels", None)
    node = node_factory("-p", "external_observation_topic:=/external", activate=False)
    assert node.trigger_configure() == TransitionCallbackReturn.FAILURE
    assert not node._active and node._object_depth_workspace is None
