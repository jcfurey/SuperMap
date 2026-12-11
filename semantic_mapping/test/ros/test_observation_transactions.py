"""Map state, correction provenance and output must agree after rejected observations."""
import numpy as np
import pytest
from supermap_msgs.msg import DenseObservation

from semantic_mapping.pipeline import SemanticMappingPipeline
from test.ros import test_dense_cloud_node as dense
from test.ros.helpers import stamp_msg
from test.ros.test_external_object_observation import correction_message, message

make_dense_node = dense.make_dense_node


def _object_node(factory):
    return factory("-p", "external_observation_topic:=/external", "-p", "pose_correction_topic:=/corrections",
                   "-p", "ground_exclusion:=false")


def _dense_node(factory):
    return factory("-p", "observation_topic:=test/matched", "-p", "allow_yoloe_labels:=true",
                   "-p", "pose_correction_topic:=/corrections")


def _object_input(stamp):
    obs = message(stamp, "left")
    obs.odometry_frame = "odom"
    obs.world_from_odometry.rotation.w = 1.
    return obs


def _dense_input(stamp, camera=True):
    obs = _object_input(stamp)
    return DenseObservation(cloud=obs.cloud, world_frame="map", world_from_cloud=obs.world_from_cloud,
                            cameras=[obs.camera] if camera else [], camera_weights=[1.] if camera else [],
                            odometry_frame="odom", world_from_odometry=obs.world_from_odometry)


def _populate(node):
    node._on_pose_correction(correction_message(1, [0., 0.]))
    for stamp in (1., 1.2):
        node._on_external_observation(_object_input(stamp))
    assert node.pipeline.object_map.objects[1].geometry_hits == 2


@pytest.mark.parametrize("kind", ["object", "dense"])
def test_stale_or_duplicate_revision_cannot_unblock_graph_mismatch(kind, request):
    if kind == "object":
        node = _object_node(request.getfixturevalue("node_factory"))
        submit = node._on_external_observation
        obs = _object_input(1.)
    else:
        node = _dense_node(request.getfixturevalue("make_dense_node"))
        submit = node._on_observation
        obs = _dense_input(1.)
    node._on_pose_correction(correction_message(3, [0., 0.]))
    node._on_pose_correction(correction_message(4, [8., 8.], graph_id="another-graph"))
    assert node._pose_graph_blocked
    for revision in (1, 3):
        node._on_pose_correction(correction_message(revision, [0., 0.]))
        submit(obs)
        assert node._pose_graph_blocked and not node._capture_registry.captures
    node._on_pose_correction(correction_message(5, [0., 0.]))
    submit(obs)
    assert not node._pose_graph_blocked and len(node._capture_registry.captures) == 1


@pytest.mark.parametrize("kind", ["object", "dense"])
def test_reassigned_capture_sessions_do_not_advance_the_map(kind, request, tmp_path):
    if kind == "object":
        node = _object_node(request.getfixturevalue("node_factory"))
        _populate(node)
    else:
        node = _dense_node(request.getfixturevalue("make_dense_node"))
        node._on_pose_correction(correction_message(1, [0., 0.]))
        node._on_observation(_dense_input(1.))
    revision = correction_message(2, [2., 2.])
    revision.sessions = [0, 1]
    revision.session_starts = [stamp_msg(.5), stamp_msg(.7)]
    for keyframe in revision.keyframes:
        keyframe.session = 1
    node._on_pose_correction(revision)
    assert node._pose_graph_blocked and node._correction_field.revision == 1
    assert {c.session for c in node._capture_registry.captures.values()} == {0}
    if kind == "object":
        node._save_map(str(tmp_path))
        node._load_map(str(tmp_path))
        assert node.pipeline.object_map.objects[1].geometry_hits == 2
    node._on_pose_correction(correction_message(3, [0., 0.]))
    assert not node._pose_graph_blocked and node._correction_field.revision == 3


def test_failed_correction_during_restore_keeps_live_map_and_query_epoch(node_factory, tmp_path, monkeypatch):
    node = _object_node(node_factory)
    _populate(node)
    node._save_map(str(tmp_path))
    node._on_pose_correction(correction_message(2, [4., 4.]))
    live, registry, result = node.pipeline, node._capture_registry, node._last_result
    points = live.object_map.objects[1].points_world.copy()
    epoch = node._grounding_epoch
    correct = SemanticMappingPipeline.apply_pose_corrections

    def fail_after_correction(pipeline, *args, **kwargs):
        assert correct(pipeline, *args, **kwargs)
        raise ValueError("failed after moving geometry")

    with monkeypatch.context() as patch:
        patch.setattr(SemanticMappingPipeline, "apply_pose_corrections", fail_after_correction)
        with pytest.raises(ValueError, match="failed after moving geometry"):
            node._load_map(str(tmp_path))
    assert node.pipeline is live and node._capture_registry is registry and node._last_result is result
    assert node._grounding_epoch == epoch and node._pending_pose_provenance is None
    np.testing.assert_array_equal(node.pipeline.object_map.objects[1].points_world, points)
    node._load_map(str(tmp_path))
    np.testing.assert_allclose(node.pipeline.object_map.objects[1].points_world, points)
    assert node._grounding_epoch > epoch


@pytest.mark.parametrize("fail_stage", ["annotate", "result"])
def test_failed_dense_batch_rolls_back_correction_and_allows_retry(make_dense_node, monkeypatch, fail_stage):
    node = _dense_node(make_dense_node)
    node._on_pose_correction(correction_message(1, [0., 0.]))
    node._on_observation(_dense_input(1., camera=False))
    pipeline, registry = node.pipeline, node._capture_registry
    assert pipeline.stamp == 1. and registry.next_id == 1
    previous = node._latest_result
    points, semantic = pipeline.points.copy(), pipeline.semantic.copy()
    labels = pipeline.labels.copy()
    node._on_pose_correction(correction_message(2, [3., 3.]))
    obs = _dense_input(1.2)
    original = getattr(pipeline, fail_stage)
    calls = []

    def fail_after_update(*args, **kwargs):
        original(*args, **kwargs)
        calls.append(pipeline.stamp)
        raise RuntimeError("injected backend failure")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, fail_stage, fail_after_update)
        node._on_observation(obs)
    assert calls == [pytest.approx(1.2)]
    assert node._stats.get("clouds_rejected") == 1
    assert node.pipeline is pipeline and node._capture_registry is registry and registry.next_id == 1
    assert node._applied_revision == 1 and node._latest_result is previous
    assert pipeline.stamp == 1. and pipeline.labels == labels and not pipeline._annotation_sources
    np.testing.assert_array_equal(pipeline.points, points)
    np.testing.assert_array_equal(pipeline.semantic, semantic)
    assert len(node.published_clouds) == len(node.published_maps) == 1
    node._on_observation(obs)
    assert node._stats.get("clouds_processed") == 2 and node._stats.get("pose_graph_rebuilds") == 1
    assert node._applied_revision == 2 and node._capture_registry.next_id == 2
    assert pipeline.stamp == pytest.approx(1.2) and "chair" in pipeline.labels.values()
    assert len(node.published_clouds) == len(node.published_maps) == 2


def test_malformed_clouds_do_not_exhaust_capture_registry(make_dense_node):
    node = _dense_node(make_dense_node)
    node._on_pose_correction(correction_message(1, [0., 0.]))
    node._capture_registry.max_captures = 3
    for i in range(3):
        obs = _dense_input(i + 1., camera=False)
        obs.cloud.row_step = 0
        node._on_observation(obs)
    assert node._stats.get("clouds_rejected") == 3 and node._capture_registry.next_id == 0
    node._on_observation(_dense_input(4., camera=False))
    assert node._stats.get("clouds_processed") == 1 and node._capture_registry.next_id == 1
