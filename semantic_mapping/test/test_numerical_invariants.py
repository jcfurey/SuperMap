"""Geometric checks with analytic answers, independent of backend parity."""
import math

import numpy as np
import pytest

from semantic_mapping import geometry_utils as gu, native
from semantic_mapping.multi_camera import vote_labels
from semantic_mapping.oriented_boxes import ObbPolicy, fit_gravity_box, object_normals
from semantic_mapping.scene_graph import _footprint_iou


@pytest.fixture(params=["reference", "native"])
def backend(request, monkeypatch):
    if request.param == "native" and native.kernels is None:
        pytest.skip("native kernels unavailable")
    kernels = native.kernels if request.param == "native" else None
    for name in ("kernels", "object_kernels", "object_obb_kernels", "annotation_kernels"):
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


@pytest.mark.parametrize("tolerance", [18., .2, 1.e-6])
def test_inclusive_angular_gate_is_rotation_invariant(backend, tolerance):
    # Normals on both boundaries. The resultant magnitude is cos(4*tol).
    policy = ObbPolicy(angular_tolerance_deg=tolerance, min_consensus=.05)
    p = np.column_stack((np.arange(10), np.zeros((10, 2))))
    for yaw in np.arange(-180., 180., 7.):
        angles = np.deg2rad(yaw) + np.deg2rad([-tolerance, tolerance]*5)
        normals = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(10)))
        fit = fit_gravity_box(p, normals, np.ones(10, bool), np.ones(10), np.ones(10),
                              .1, 0., policy)
        assert fit.valid and fit.inlier_fraction == 1.
        assert fit.angular_rms == pytest.approx(math.radians(tolerance), abs=1.e-14)


def test_nonfinite_projection_carries_no_evidence():
    if not hasattr(native.kernels, "classify_object_projection"):
        pytest.skip("native object classification unavailable")
    states, residual, pixels = native.kernels.classify_object_projection(
        np.zeros((3, 2)), np.array([np.inf, -np.inf, np.nan]), np.ones((1, 1)), .1, 0)
    np.testing.assert_array_equal(states, [3, 3, 3])
    assert np.isnan(residual).all()
    assert np.all(pixels == -1)


@pytest.mark.parametrize("span, width, cell", [
    (3.e6, .006, .001),           # aspect ratio 500,000,000 to one
    (2.**32, 2.**32 - 1., 1.),  # a linear XY cell index would wrap at 2**64
    (8., 4., .5),
])
def test_two_dimensional_support_survives_extreme_aspect_or_span(backend, span, width, cell):
    points = np.array([[x, y, .0625*x + .125*y + 1.] for x in (0., span) for y in (0., width)])
    plane, fitted = gu.fit_ground_plane(points, cell_m=cell, return_fitted=True)
    assert fitted
    np.testing.assert_allclose(plane, [.0625, .125, 1.], rtol=0., atol=1e-6)
    _, fitted = gu.fit_ground_plane(points[:2], cell_m=cell, return_fitted=True)
    assert not fitted


def test_ground_fit_does_not_claim_a_fit_without_iterations(backend):
    p = np.eye(3)
    _, fitted = gu.fit_ground_plane(p, iterations=0, return_fitted=True)
    assert not fitted
    with pytest.raises(ValueError):
        gu.fit_ground_plane(p, cell_m=0.)


def _distant_plane():
    # All input coordinates are exactly representable even after translation.
    return np.array([(x, y, x/4-y/2) for x in range(-2, 4) for y in range(-1, 4)])/1024. + 2.**40


def _assert_tilt(normals, reliable):
    assert reliable.all()
    np.testing.assert_allclose(np.cross(normals, [-.25, .5, 1.]), 0., rtol=0., atol=1e-13)


def test_normals_are_invariant_to_world_translation(backend):
    p = _distant_plane()
    _assert_tilt(*object_normals(p, ObbPolicy(normal_radius=.02))[:2])
    if backend is not None:
        _assert_tilt(*backend.surface_normals(p, np.arange(len(p)), .02, 32, 1))


def test_cuda_normals_on_distant_plane():
    k = native.kernels
    if not hasattr(k, "CudaSurfaceWorkspace") or not k.cuda_projection_available():
        pytest.skip("CUDA surface unavailable")
    result = k.CudaSurfaceWorkspace().graph(_distant_plane(), .02, .02, 32, .95, .001)
    _assert_tilt(*result[:2])


def test_invalid_depth_does_not_hide_a_valid_return(backend):
    u = np.array([1, 1, 0, 0, 2, 2])
    v = np.zeros(len(u), dtype=np.int64)
    z = np.array([np.nan, 2., 0., -1., np.inf, 3.])
    buffer = gu.splat_depth_buffer(u, v, z, 100., 4, 1, .04, 5)
    np.testing.assert_array_equal(buffer, [2., 2., 2., 2.])
    for radius, tail in [(0., True), (.04, False)]:
        visible = gu.occlusion_visible(u, v, z, 100., 4, 1, radius_m=radius, keep_dense_surfaces=True)
        np.testing.assert_array_equal(visible, [False, True, False, False, False, tail])
    if backend is not None:
        np.testing.assert_array_equal(backend.depth_image(u, v, z, 4, 1), [[0., 2., 3., 0.]])


def test_votes_ignore_invalid_weights_and_report_only_contributors(backend):
    ids = np.array([[1, 4, 2], [2, 5, 3], [2, 4, 4], [2, 5, 4]], dtype=np.int32)
    weights = [[np.inf, .5, 0.], [.25, .25, np.nan], [.5, 0., -1.], [np.nan, .25, np.inf]]
    label, score, bits = vote_labels(ids, weights)
    np.testing.assert_array_equal(label, [2, 4, 0])
    np.testing.assert_array_equal(score, [.75, .5, 0.])
    np.testing.assert_array_equal(bits, [0b0110, 0b0001, 0])
    with pytest.raises(ValueError, match="32"):
        vote_labels(np.ones((33, 1)), np.ones((33, 1)))
