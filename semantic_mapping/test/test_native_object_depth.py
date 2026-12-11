"""Native measured-depth pipeline parity and reusable workspace contracts."""
from array import array
import struct

import numpy as np
import pytest

from semantic_mapping import geometry_utils as gu, native, ros_msgs

K = native.kernels
pytestmark = pytest.mark.skipif(not hasattr(K, "CpuObjectDepthWorkspace"),
                                reason="native depth workspace unavailable")


@pytest.mark.parametrize("big", [False, True])
@pytest.mark.parametrize("homogeneous", [False, True])
@pytest.mark.parametrize("ros", [False, True], ids=["buffer", "ros"])
def test_decode_organized_mixed_unaligned_cloud(monkeypatch, big, homogeneous, ros):
    width, height, step, row = 3, 2, 19, 61
    record = struct.Struct((">" if big else "<") + "xfhdxxxx")
    raw = bytearray(height * row)
    values = [(1.25, -7, 13.), (-0., 4, 0.), (np.nan, 3, 2.),
              (2., 8, np.inf), (-3.7, -32768, -.5), (4., 1, 3.25)]
    for i, value in enumerate(values):
        record.pack_into(raw, i // width * row + i % width * step, *value)
    if not ros:
        expected = np.array([record.unpack_from(raw, i // width * row + i % width * step) for i in (0, 1, 4, 5)])
        if homogeneous:
            expected = np.column_stack((expected, np.ones(len(expected))))
        actual = K.decode_object_cloud(raw, width, height, step, row, [1, 5, 7], [7, 3, 8], big, homogeneous)
        np.testing.assert_array_equal(expected.view(np.uint64), actual.view(np.uint64))
        return
    messages = pytest.importorskip("sensor_msgs.msg")
    pytest.importorskip("sensor_msgs_py.point_cloud2")
    PointCloud2, PointField = messages.PointCloud2, messages.PointField
    msg = PointCloud2(width=width, height=height, point_step=step, row_step=row,
                      is_bigendian=big, is_dense=True, data=array("B", raw),
                      fields=[PointField(name="z", offset=7, datatype=8, count=1),
                              PointField(name="x", offset=1, datatype=7, count=1),
                              PointField(name="y", offset=5, datatype=3, count=1)])
    monkeypatch.setattr(native, "object_depth_kernels", None)
    expected = ros_msgs.pointcloud_to_xyz(msg, homogeneous=homogeneous)
    monkeypatch.setattr(native, "object_depth_kernels", K)
    actual = ros_msgs.pointcloud_to_xyz(msg, homogeneous=homogeneous)
    np.testing.assert_array_equal(expected.view(np.uint64), actual.view(np.uint64))
    assert actual.shape == (4, 4 if homogeneous else 3)
    assert actual.flags.c_contiguous
    assert bytes(msg.data) == bytes(raw)
    actual[:] = 0.
    assert bytes(msg.data) == bytes(raw)


def test_decoder_rejects_bad_wire_layout_and_empty_is_owned():
    with pytest.raises(ValueError):
        K.decode_object_cloud(b"\0"*12, 2, 1, 12, 24, [0, 4, 8], [7]*3, False)
    with pytest.raises(ValueError):
        K.decode_object_cloud(b"\0"*12, 1, 1, 12, 12, [0, 4, 10], [7]*3, False)
    empty = K.decode_object_cloud(b"", 0, 0, 0, 0, [0, 4, 8], [7]*3, False, True)
    assert empty.shape == (0, 4)


@pytest.fixture(params=["cpu", "cuda"])
def workspace(request):
    if request.param == "cuda":
        if not getattr(K, "CUDA_COMPILED", False) or not K.cuda_projection_available():
            pytest.skip("CUDA unavailable")
        return K.CudaObjectDepthWorkspace()
    return K.CpuObjectDepthWorkspace()


@pytest.mark.parametrize("grid", [1, 3, 9])
@pytest.mark.parametrize("radius,cap", [(0., 8), (.27, 8), (1., 0), (3.5, 64)])
def test_random_depth_and_reused_workspace(monkeypatch, workspace, grid, radius, cap):
    # Non-diagonal calibration (incl. skew), out-of-frame points, ties and
    # repeated exact pixels; rerun with changed dimensions and point count.
    rng = np.random.default_rng(81)
    calibration = np.array([[44., .9, 30.], [0., 41., 22.], [0., 0., 1.]])
    for n, w, h in [(2300, 61, 45), (47, 61, 45), (800, 73, 81), (138, 61, 45)]:
        points = rng.uniform(-9, 9, (n, 3))
        points[0] = [0., 0., -1.]
        points[1] = [0., 0., 1e-7]
        points[2] = points[3]
        kwargs = dict(splat_radius_m=radius, splat_max_px=cap,
                      occlusion_gap_m=.3, occlusion_grid_px=grid)
        monkeypatch.setattr(native, "object_depth_backend", "reference")
        expected = gu.rasterize_depth(points, calibration, w, h, **kwargs)
        # Also compare against the all-NumPy depth path.
        monkeypatch.setattr(native, "kernels", None)
        pure = gu.rasterize_depth(points, calibration, w, h, **kwargs)
        monkeypatch.setattr(native, "kernels", K)
        np.testing.assert_array_equal(expected, pure)
        actual = gu.rasterize_depth(points, calibration, w, h, workspace=workspace, **kwargs)
        np.testing.assert_array_equal(actual, expected)
        timing = workspace.last_timing
        assert timing["surviving"] <= timing["projected"] <= n
        if timing["device_capacity_bytes"]:
            n_front = np.count_nonzero(points[:, 2] > 1e-6)
            assert timing["upload_bytes"] == n_front * 24
            assert timing["download_bytes"] == n_front * 4


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("low,high", [(0., 0.), (.1, 4.2), (1.0, 0.), (0., 50.)])
def test_range_filter_keeps_thresholds_and_preserves_raw_image(monkeypatch, dtype, low, high):
    if not hasattr(K, "filter_depth"):
        pytest.skip("native depth filter unavailable")
    rng = np.random.default_rng(817)
    depth = rng.uniform(-1., 65., size=(97, 151)).astype(dtype)
    for i, bound in enumerate([dtype(low), dtype(high)]):
        depth[i, :3] = [np.nextafter(bound, dtype(-np.inf)), bound, np.nextafter(bound, dtype(np.inf))]
    depth[2, :5] = [np.inf, -np.inf, np.nan, -0., np.finfo(dtype).max]
    original = depth.copy()
    actual = K.filter_depth(depth, low, high)
    monkeypatch.setattr(native, "kernels", None)
    expected = gu.filter_depth_range(depth, low, high)
    assert actual.dtype == expected.dtype == depth.dtype
    assert actual.tobytes() == expected.tobytes()
    assert depth.tobytes() == original.tobytes() and not np.shares_memory(actual, depth)


def test_range_filter_cannot_expose_background(workspace):
    points = np.array([[0., 0., .5], [0., 0., 5.], [3., 0., 3.]])
    image = gu.rasterize_depth(points, np.eye(3), 3, 1, workspace=workspace)
    np.testing.assert_array_equal(gu.filter_depth_range(image, 1., 10.), [[0., 3., 0.]])
    np.testing.assert_array_equal(image, [[.5, 3., 0.]])


def test_zero_cap_keeps_adjacent_pixels_on_coarse_grid(workspace):
    z = np.array([1., 2., 3., 4.])
    image = workspace.rasterize(z*np.array([0., 0., 1., 2.]), np.zeros(4), z,
                                6, 2, 100., .1, 0, .2, 2)
    np.testing.assert_array_equal(image, [[1., 3., 4., 0., 0., 0.], [0.]*6])


def test_round_ties_dense_neighbor_bypass_and_measured_only(workspace):
    # Fine 2x2 far surface beside one close point: retain the dense far
    # surface but suppress the isolated far return. Nearby holes stay zero.
    u = np.array([2., 3., 4., 3., 4., 1., 7.5, 6.5, -.5, -.5000000001, 8.5])
    v = np.array([3., 3., 3., 4., 4., 3., 0., 0., 0., 0., 0.])
    z = np.array([1., 3., 3., 3., 3., 3., 5., 6., 7., 8., 9.])
    out = workspace.rasterize(u*z, v*z, z, 9, 8, 10., .3, 8, .3, 1)
    assert out[3, 2] == 1.
    assert np.all(out[3:5, 3:5] == 3.)
    assert out[3, 1] == 0. and out[2, 2] == 0.
    no_splat = workspace.rasterize(u*z, v*z, z, 9, 8, 10., 0., 8, .3, 1)
    assert no_splat[0, 8] == 5. and no_splat[0, 6] == 6. and no_splat[0, 0] == 7.
    clean = workspace.rasterize(np.array([0.]), np.array([0.]), np.array([4.]), 9, 8, 10., .3, 8, .3, 1)
    assert np.count_nonzero(clean) == 1 and clean[0, 0] == 4.
    # A subsequent invocation must not mutate a prior result.
    assert out[3, 2] == 1. and np.all(out[3:5, 3:5] == 3.)


def test_invalid_raster_layout(workspace):
    with pytest.raises(ValueError):
        workspace.rasterize(np.ones(2), np.ones(3), np.ones(2), 2, 2, 1., 0., 8, .3, 1)
    with pytest.raises(ValueError):
        workspace.rasterize(np.ones(2), np.ones(2), np.ones(2), 2, 2, 1., -.1, 8, .3, 1)


@pytest.mark.parametrize("code,fmt,value", [
    (1, "b", -128), (2, "B", 255), (3, "h", -32768), (4, "H", 65535),
    (5, "i", -2147483648), (6, "I", 4294967295), (7, "f", -1.25), (8, "d", 3.125),
])
@pytest.mark.parametrize("big", [False, True])
def test_each_scalar_datatype(code, fmt, value, big):
    record = struct.Struct((">" if big else "<") + "x" + fmt * 3)
    raw = record.pack(value, value, value)
    size = struct.calcsize(fmt)
    out = K.decode_object_cloud(raw, 1, 1, len(raw), len(raw),
                                [1, 1+size, 1+2*size], [code]*3, big)
    np.testing.assert_array_equal(out, np.full((1, 3), value, dtype=np.float64))


def test_backend_ablation_and_global_reference(monkeypatch):
    monkeypatch.setattr(native, "object_depth_backend", "cpu")
    monkeypatch.setattr(native, "object_depth_kernels", K)
    assert isinstance(native.object_depth_workspace(), K.CpuObjectDepthWorkspace)
    monkeypatch.setattr(native, "object_depth_backend", "reference")
    assert native.object_depth_workspace() is None
    monkeypatch.setattr(native, "kernels", None)
    monkeypatch.setattr(native, "object_depth_backend", "cuda")
    assert native.object_depth_workspace() is None
