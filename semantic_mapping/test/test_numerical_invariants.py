"""Geometric checks with analytic answers, independent of backend parity."""
import math

import numpy as np
import pytest

from semantic_mapping import geometry_utils as gu, native
from semantic_mapping.oriented_boxes import ObbPolicy, fit_gravity_box
from semantic_mapping.scene_graph import _footprint_iou


@pytest.fixture(params=["reference", "native"])
def backend(request, monkeypatch):
    if request.param == "native" and native.kernels is None:
        pytest.skip("native kernels unavailable")
    kernels = native.kernels if request.param == "native" else None
    for name in ("kernels", "object_kernels", "object_obb_kernels"):
        monkeypatch.setattr(native, name, kernels)
    return kernels


@pytest.mark.parametrize("side", [1.e-8, 1., 1.e8])
def test_overlap_is_dimensionless(backend, side):
    # Two cubes shifted by half a side: intersection 1/2, union 3/2.
    a = np.array([0., 0., 0., side, side, side])
    b = a + np.array([.5, 0., 0., .5, 0., 0.])*side
    boxes = np.stack((a, b, np.zeros(6)))
    xy = boxes[:, [0, 1, 3, 4]]
    expected = [[1., 1./3., 0.], [1./3., 1., 0.], [0., 0., 0.]]
    np.testing.assert_allclose(gu.iou_xyxy_matrix(xy, xy), expected)
    np.testing.assert_allclose(gu.iou_3d_matrix(boxes, boxes), expected)
    np.testing.assert_allclose(_footprint_iou(boxes, boxes[[1, 0, 2]]), [1./3., 1./3., 0.])
    assert gu.iou_xyxy(xy[0], xy[1]) == pytest.approx(1./3.)
    assert gu.iou_3d(a, b) == pytest.approx(1./3.)
    assert gu.overlap_3d(a, b) == pytest.approx(.5)


@pytest.mark.parametrize("yaw", [1.25, -1.25, 44.99, -44.99, 89.99])
@pytest.mark.parametrize("outliers", [0, 2])
def test_narrow_yaw_consensus_between_bins_and_across_wrap(backend, yaw, outliers):
    # Eight coplanar or perpendicular face normals, optionally two outliers
    # that pull the global mean outside the 0.2 degree inlier tolerance.
    theta = np.deg2rad(yaw + np.array([-.05, .05, 89.95, 90.05, 179.95,
                                      180.05, 269.95, 270.05] + [20.]*outliers))
    n = len(theta)
    points = np.column_stack((np.arange(n), np.zeros((n, 2))))
    normals = np.column_stack((np.cos(theta), np.sin(theta), np.zeros(n)))
    fit = fit_gravity_box(points, normals, np.ones(n, bool), np.ones(n), np.ones(n),
                          .1, 0., ObbPolicy(angular_tolerance_deg=.2))
    assert fit.valid
    assert math.remainder(fit.yaw-math.radians(yaw), math.pi/2.) == pytest.approx(0., abs=1e-14)
    assert fit.inlier_fraction == pytest.approx(8./n)
    assert fit.angular_rms == pytest.approx(math.radians(.05), abs=1e-14)


def test_zero_footprint_only_occludes_at_the_same_pixel(backend):
    visible = gu.occlusion_visible(np.array([0, 0, 1, 2]), np.zeros(4, dtype=np.int64),
                                   np.array([1., 2., 3., 4.]), 100., 6, 2,
                                   radius_m=.1, max_px=0, grid_px=2, gap_m=.2)
    np.testing.assert_array_equal(visible, [True, False, True, True])


def test_nonfinite_projection_carries_no_evidence():
    if not hasattr(native.kernels, "classify_object_projection"):
        pytest.skip("native object classification unavailable")
    states, residual, pixels = native.kernels.classify_object_projection(
        np.zeros((3, 2)), np.array([np.inf, -np.inf, np.nan]), np.ones((1, 1)), .1, 0)
    np.testing.assert_array_equal(states, [3, 3, 3])
    assert np.isnan(residual).all()
    assert np.all(pixels == -1)
