"""Absolute pose conventions, bad revisions, and byte-for-byte decoder parity."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from semantic_mapping import native
from semantic_mapping.dense_cloud import rigid_transform
from semantic_mapping.pose_graph import CorrectionField, explicit_transform


def _time(t):
    return NS(sec=1_760_000_000 + t//1000, nanosec=(t % 1000)*1_000_000)


def _frame(session, t, q=(0., 0., 0., 1.), p=(1., 2., 3.)):
    transform = NS(rotation=NS(x=q[0], y=q[1], z=q[2], w=q[3]),
                   translation=NS(x=p[0], y=p[1], z=p[2]))
    return NS(session=session, stamp=_time(t), map_from_odometry=transform)


def _message(frames):
    return NS(header=NS(frame_id="map"), odometry_frame="odom", graph_id="test", revision=1,
              sessions=[7, 91], session_starts=[_time(2000), _time(0)], keyframes=frames)


@pytest.fixture(params=["native", "reference"])
def backend(request, monkeypatch):
    if request.param == "native" and native.pose_kernels is None:
        pytest.skip("native correction decoder unavailable")
    if request.param == "reference":
        monkeypatch.setattr(native, "pose_kernels", None)


def test_unit_quaternion_sign_and_pose_convention(backend):
    q = np.array([.5, .5, .5, .5])  # 120 degrees around (1,1,1), x -> y -> z
    for scale in (1., -1., 1.0005, -.9995):
        t = explicit_transform(_frame(7, 0, q*scale).map_from_odometry)
        np.testing.assert_allclose(t @ [5., 7., 11., 1.], [12., 7., 10., 1.], atol=1e-14)
        assert rigid_transform(t) is t
        np.testing.assert_allclose(np.linalg.det(t[:3, :3]), 1., atol=1e-14)
    for bad in (np.zeros(4), q*1.002, [np.inf, 0., 0., 1.], [0., np.nan, 0., 1.]):
        with pytest.raises(ValueError, match="quaternion"):
            CorrectionField.from_msg(_message([_frame(91, 0, bad)]))


def test_rigid_checks_strides_shear_reflection_and_shape(backend):
    a = np.eye(8)[::2, ::2]
    assert rigid_transform(a) is a
    for i, j, value in [(0, 1, .001), (2, 2, -1.), (3, 2, .01), (0, 3, np.nan), (3, 3, 0.)]:
        b = a.copy()
        b[i, j] = value
        with pytest.raises(ValueError, match="rigid"):
            rigid_transform(b)
    with pytest.raises(ValueError, match="rigid"):
        rigid_transform(np.zeros((4, 3)))


def test_session_restart_boundaries_and_invalid_graphs(backend):
    f = CorrectionField.from_msg(_message([_frame(7, 2000), _frame(91, 1999)]))
    assert f.session_for(1_760_000_001.999) == 91
    assert f.session_for(1_760_000_002.) == 7
    assert list(f.keyframes) == [7, 91]
    for bad in ([_frame(7, 1999)], [_frame(91, 2000)], [_frame(42, 1)],
                [_frame(7, 2000), _frame(7, 2000)], [_frame(7, 2000, p=(1., 2., np.inf))]):
        with pytest.raises(ValueError):
            CorrectionField.from_msg(_message(bad))
    with pytest.raises(ValueError, match="capacity"):
        CorrectionField.from_msg(_message([_frame(7, 2000)]*100_001))


def test_bulk_decoder_matches_reference_and_independent_rotation(monkeypatch):
    if native.pose_kernels is None:
        pytest.skip("native correction decoder unavailable")
    rng = np.random.default_rng(483)
    q = rng.normal(size=(3000, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    p = rng.normal(size=(len(q), 3))
    msg = _message([_frame(91 if i < 2000 else 7, int(i), q[i], p[i])
                    for i in rng.permutation(len(q))])
    actual = CorrectionField.from_msg(msg)
    monkeypatch.setattr(native, "pose_kernels", None)
    expected = CorrectionField.from_msg(msg)
    for session, section in [(91, slice(None, 2000)), (7, slice(2000, None))]:
        times, poses = actual.keyframes[session]
        assert times.tobytes() == expected.keyframes[session][0].tobytes()
        assert poses.tobytes() == expected.keyframes[session][1].tobytes()
        np.testing.assert_allclose(poses[:, :3, :3], Rotation.from_quat(q[section]).as_matrix(),
                                   rtol=0., atol=2e-15)
        np.testing.assert_array_equal(poses[:, :3, 3], p[section])
        query = np.linspace(times[0]-.01, times[-1]+.01, 61)
        np.testing.assert_array_equal(actual.at_many(query, session), expected.at_many(query, session))
