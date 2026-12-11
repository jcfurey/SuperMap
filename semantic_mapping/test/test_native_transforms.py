"""FP64 point transform and projection checks, including the BLAS boundary."""
import itertools

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from semantic_mapping import geometry_utils as gu, native
from semantic_mapping.dense_cloud import transform_world_points


@pytest.mark.parametrize("n", [0, 1, 2, 3, 7, 64, 133, 4099, 65537])
def test_transforms_preserve_original_reduction_and_inputs(n, monkeypatch):
    rng = np.random.default_rng(n+452)
    p = rng.standard_normal((n, 6))[:, ::2]
    t = np.eye(4)
    t[:3, :3] = Rotation.from_rotvec([.37, .1, -.62]).as_matrix()
    t[:3, 3] = [.15, -.83, .37]
    original = p.copy()
    homogeneous = gu.transform_points(t, p)
    np.testing.assert_array_equal(p, original)
    p[::11, 0] = np.nan
    p[1::17, 2] = -np.inf
    world = transform_world_points(p, t)
    monkeypatch.setattr(native, "native_transforms", False)
    assert homogeneous.tobytes() == gu.transform_points(t, original).tobytes()
    assert world.tobytes() == transform_world_points(p, t).tobytes()
    assert not np.shares_memory(world, p)
    assert not np.shares_memory(homogeneous, p)


def test_signed_zero_and_one_finite_return():
    p = np.array(list(itertools.product([0., -0., 1., -1.], repeat=3)))
    t = np.diag([-1., -1., 1., 1.])
    t[:3, 3] = -0.
    assert transform_world_points(p, t).tobytes() == transform_world_points(p, t, use_native=False).tobytes()
    p[1:, 0] = np.inf
    p[0] = [1.24, 1.53, -.87]
    t[:3, :3] = Rotation.from_euler("xyz", [.15, .78, -.99]).as_matrix()
    assert transform_world_points(p, t).tobytes() == transform_world_points(p, t, use_native=False).tobytes()


def test_unknown_arithmetic_retains_numpy(monkeypatch):
    class DifferentOrder:
        @staticmethod
        def transform_xyz(points, *args, **kwargs):
            return np.full_like(points, 17.)

    monkeypatch.setattr(native, "kernels", DifferentOrder)
    assert native.dot_mode() is None
    p = np.arange(15.).reshape(5, 3)
    np.testing.assert_array_equal(transform_world_points(p, np.eye(4)), p)
    np.testing.assert_array_equal(gu.transform_points(np.eye(4), p), p)


@pytest.mark.parametrize("fused", [False, True])
def test_native_transform_known_rotation_and_bad_layout(fused):
    if not hasattr(native.kernels, "transform_xyz"):
        pytest.skip("native transform unavailable")
    t = np.array([[0., -1., 0., 4.], [1., 0., 0., 5.], [0., 0., 1., 6.], [0., 0., 0., 1.]])
    p = np.array([[3., 2., 1.], [0., np.inf, 0.]])
    actual = native.kernels.transform_xyz(p, t, fused, True)
    np.testing.assert_array_equal(actual, [[2., 8., 7.], [0., np.inf, 0.]])
    np.testing.assert_array_equal(native.kernels.transform_xyz(p[:1], t, fused, False), [[2., 8., 7.]])
    with pytest.raises(ValueError):
        native.kernels.transform_xyz(p[:, :2], t, fused, False)
    with pytest.raises(ValueError):
        native.kernels.transform_xyz(p, t[:3], fused, True)
