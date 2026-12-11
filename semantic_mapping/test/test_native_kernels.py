"""The compiled supermap_kernels agree with the NumPy/SciPy reference they replace.

Skipped when the kernels are not installed (``pip install ./supermap_kernels``
or a colcon build) or disabled with ``SUPERMAP_NATIVE_KERNELS=0``.
"""
import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from semantic_mapping import dense_cloud as dc, geometry_utils, native
from semantic_mapping.types import CameraIntrinsics, Detection2D

pytestmark = pytest.mark.skipif(native.kernels is None, reason="supermap_kernels not installed or disabled")
K = native.kernels
PYTHON = dc.DenseCloudConfig(native_kernels=False, max_map_voxels=1_000_000)


def _room(n, seed=0):
    """Noisy walls, floor and a volume of clutter: no two neighbours equidistant."""
    rng = np.random.default_rng(seed)
    k = n // 4
    cloud = np.concatenate([
        np.column_stack([rng.uniform(0, 6, k), rng.uniform(0, 3, k), rng.normal(0, .005, k)]),
        np.column_stack([rng.uniform(0, 6, k), rng.normal(0, .005, k), rng.uniform(0, 2, k)]),
        np.column_stack([rng.uniform(0, 6, k), 3 + rng.normal(0, .005, k), rng.uniform(0, 2, k)]),
        np.column_stack([rng.uniform(0, 6, k), rng.uniform(.5, 2.5, k), rng.uniform(0, .8, k)])])
    cells = np.floor(cloud / PYTHON.voxel_size).astype(np.int64)
    _, first = np.unique(geometry_utils.pack_voxel_keys(cells), return_index=True)
    return cloud[first]


def _surfaces(n, seed):
    """Separate noisy surfaces (floor, table top, wall, ramp): several regions."""
    rng = np.random.default_rng(seed)
    k = n // 4
    noise = lambda: rng.normal(0, .004, k)  # noqa: E731
    x, y = rng.uniform(0, 1, k), rng.uniform(0, 1, k)
    cloud = np.concatenate([
        np.column_stack([6 * x, 3 * y, noise()]),
        np.column_stack([1 + x, 1 + y, .8 + noise()]),
        np.column_stack([6 * x, 3.5 + noise(), .3 + 1.7 * y]),
        np.column_stack([3 + 2 * x, .5 + 2 * y, .3 + .8 * x + noise()])])
    cells = np.floor(cloud / PYTHON.voxel_size).astype(np.int64)
    _, first = np.unique(geometry_utils.pack_voxel_keys(cells), return_index=True)
    return cloud[first]


@pytest.fixture(scope="module")
def room():
    points = _room(60_000)
    normals, reliable = dc._surface_normals(points, cKDTree(points), np.arange(len(points)), PYTHON)
    return points, normals, reliable


def test_normals_match_the_reference(room):
    points, normals, reliable = room
    index = np.arange(len(points))
    native_normals, native_reliable = K.surface_normals(points, index, PYTHON.normal_radius, PYTHON.max_neighbors, -1)
    np.testing.assert_array_equal(native_reliable, reliable)
    alignment = np.abs(np.einsum("ij,ij->i", native_normals, normals))  # eigenvector signs are arbitrary
    assert alignment[reliable].min() > 1 - 1e-12
    subset = np.random.default_rng(1).choice(len(points), 5000, replace=False)
    sub_normals, sub_reliable = K.surface_normals(points, subset, PYTHON.normal_radius, PYTHON.max_neighbors, 1)
    np.testing.assert_array_equal(sub_normals, native_normals[subset])  # thread count and query set never matter
    np.testing.assert_array_equal(sub_reliable, native_reliable[subset])


def test_edges_match_the_reference_in_order(room):
    points, normals, reliable = room
    cosine = np.cos(np.radians(PYTHON.normal_angle_deg))
    for index in (np.arange(len(points)), np.flatnonzero(np.random.default_rng(2).random(len(points)) < .1)):
        expected = dc._surface_edges(points, cKDTree(points), normals, reliable, index, PYTHON)
        for workers in (1, -1):
            actual = K.surface_edges(points, normals, reliable, index, PYTHON.neighbor_radius, PYTHON.max_neighbors,
                                     cosine, PYTHON.plane_tolerance, workers)
            for a, b in zip(actual, expected):
                assert a.dtype == np.int32
                np.testing.assert_array_equal(a, b)


def test_components_are_numbered_like_scipy():
    rng = np.random.default_rng(3)
    for n, e in ((1, 0), (50, 0), (500, 300), (5000, 4000)):
        rows, cols = rng.integers(0, n, e).astype(np.int32), rng.integers(0, n, e).astype(np.int32)
        _, expected = connected_components(coo_matrix((np.ones(e, np.uint8), (rows, cols)), shape=(n, n)), directed=False)
        np.testing.assert_array_equal(K.connected_components(n, rows, cols), expected)
    for n in (0, 5):
        assert K.connected_components(n, np.zeros(0, np.int32), np.zeros(0, np.int32)).tolist() == list(range(n))


def test_within_matches_the_kdtree_and_excludes_the_exact_radius():
    rng = np.random.default_rng(4)
    points, seeds = rng.uniform(0, 5, (20000, 3)), rng.uniform(0, 5, (300, 3))
    for radius in (.05, .2, 1.0):
        np.testing.assert_array_equal(K.within(points, seeds, radius, -1), dc._within(points, seeds, radius))
    exact = np.array([[0., 0, 0], [.25, 0, 0], [np.nextafter(.25, 0), 0, 0]])
    assert K.within(exact, exact[:1], .25, 1).tolist() == dc._within(exact, exact[:1], .25).tolist() == [True, False, True]
    assert not K.within(points, np.zeros((0, 3)), .2, 1).any()


def test_edge_remap_matches_the_numpy_expression():
    rng = np.random.default_rng(5)
    old_n, new_n, e = 1000, 900, 20000
    rows, cols = rng.integers(0, old_n, e).astype(np.int32), rng.integers(0, old_n, e).astype(np.int32)
    old_to_new = np.full(old_n, -1, np.int32)
    survivors = rng.choice(old_n, new_n - 50, replace=False)
    old_to_new[survivors] = rng.permutation(new_n)[:len(survivors)]
    dirty = rng.random(new_n) < .2
    r, c = old_to_new[rows], old_to_new[cols]
    keep = (r >= 0) & (c >= 0)
    keep &= ~dirty[r]
    fresh = rng.integers(0, new_n, (2, 300)).astype(np.int32)
    for workers in (1, -1):
        actual = K.remap_edges(rows, cols, old_to_new, dirty, fresh[0], fresh[1], workers)
        np.testing.assert_array_equal(actual[0], np.concatenate([r[keep], fresh[0]]))
        np.testing.assert_array_equal(actual[1], np.concatenate([c[keep], fresh[1]]))


def test_splat_is_bit_identical(monkeypatch):
    rng = np.random.default_rng(6)
    w, h = 97, 61
    us, vs = rng.integers(0, w, 3000), rng.integers(0, h, 3000)
    z = rng.uniform(.2, 40, 3000)
    z[:6] = [1e-9, 1e300, np.inf, .05, .5, 1.0]  # huge, cap-sized and zero-sized footprints
    us[:4], vs[:4] = [0, w - 1, 0, w - 1], [0, h - 1, h - 1, 0]  # footprints clipped by every border
    cases = [(us, vs, z, 300.0, w, h, .05, 8), (us, vs, z, 300.0, w, h, 0.0, 8), (us, vs, z, 30.0, w, h, .3, 3),
             (us[:0], vs[:0], z[:0], 300.0, w, h, .05, 8)]
    native_results = [geometry_utils.splat_depth_buffer(*case) for case in cases]
    monkeypatch.setattr(native, "kernels", None)
    for case, result in zip(cases, native_results):
        expected = geometry_utils.splat_depth_buffer(*case)
        assert result.dtype == expected.dtype and result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)


def test_kernels_validate_their_inputs():
    points = np.zeros((4, 3))
    with pytest.raises(ValueError):
        K.surface_normals(np.zeros((4, 2)), np.arange(4), .2, 24, 1)
    with pytest.raises(IndexError):
        K.surface_normals(points, np.array([0, 4]), .2, 24, 1)
    with pytest.raises(ValueError):
        K.surface_normals(points, np.arange(4), 0.0, 24, 1)
    with pytest.raises(ValueError):
        K.surface_edges(np.array([[0., 0, 0], [np.nan, 0, 0]]), np.zeros((2, 3)), np.zeros(2, bool), np.arange(2),
                        .2, 24, .9, .04, 1)
    with pytest.raises(ValueError):
        K.within(points, np.array([[1e300, 0, 0]]), .2, 1)
    with pytest.raises(IndexError):
        K.connected_components(3, np.array([0, 3], np.int32), np.array([1, 1], np.int32))
    with pytest.raises(IndexError):
        K.remap_edges(np.array([5], np.int32), np.array([0], np.int32), np.zeros(3, np.int32), np.zeros(3, bool),
                      np.zeros(0, np.int32), np.zeros(0, np.int32))


def _camera(stamp):
    intr = CameraIntrinsics(300.0, 300.0, 160.0, 120.0, 320, 240)
    T = np.eye(4)
    T[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    T[:3, 3] = [-2.0, 1.5, 1.0]
    detections = []
    for label, (y0, y1, x0, x1) in (("chair", (100, 200, 50, 150)), ("table", (60, 180, 140, 300))):
        mask = np.zeros((240, 320), bool)
        mask[y0:y1, x0:x1] = True
        detections.append(Detection2D(np.array([x0, y0, x1, y1], float), label, 0.9, mask=mask))
    return dc.CameraLabels(stamp, intr, T, detections)


@pytest.mark.parametrize("mode", ["snapshot", "scan"])
def test_dense_pipeline_gives_the_same_map_with_either_backend(mode):
    clouds = [_surfaces(40_000, seed) for seed in (8, 9)]
    clouds.insert(1, clouds[0] + (clouds[0][:, :1] < .5) * [0, 0, .3])  # a local change at one end of the room
    results = {}
    for backend in (False, True):
        pipeline = dc.DenseCloudPipeline(dc.DenseCloudConfig(input_mode=mode, native_kernels=backend,
                                                             label_propagation_radius=.2))
        runs = []
        for i, cloud in enumerate(clouds):
            pipeline.update(cloud, float(i))
            runs.append((pipeline.annotate(_camera(float(i))), dict(pipeline.last_segmentation)))
        results[backend] = runs
    assert results[True][0][0].stats["segmentation_backend"] == "native"
    assert results[False][0][0].stats["segmentation_backend"] == "python"
    assert results[True][1][1]["incremental"]  # the local change took the incremental path
    assert results[True][0][0].stats["regions"] >= 4 and (results[True][0][0].semantic_ids > 0).sum() > 100
    for (python, python_seg), (compiled, compiled_seg) in zip(results[False], results[True]):
        assert python_seg == compiled_seg
        for field in ("region_ids", "semantic_ids", "confidence", "label_source", "camera_visible", "map_points_world",
                      "map_region_ids", "map_semantic_ids", "map_confidence", "map_label_source"):
            np.testing.assert_array_equal(getattr(compiled, field), getattr(python, field), err_msg=field)


def _reference_fit(points, *args, monkeypatch=None):
    monkeypatch.setattr(native, "kernels", None)
    try:
        return geometry_utils.fit_ground_plane(points, *args, return_fitted=True)
    finally:
        monkeypatch.undo()


def test_ground_plane_fit_matches_the_reference(monkeypatch):
    rng = np.random.default_rng(10)
    for trial in range(400):
        m = int(rng.integers(0, 1500))
        spread = (3, 3, 400)[trial % 3]  # the last one takes the hashed-cell path
        xy = rng.uniform(-spread, spread, (m, 2)) + rng.uniform(-50, 50, 2)
        z = xy @ rng.uniform(-.3, .3, 2) + rng.normal(0, .02, m) + rng.uniform(-2, 2)
        clutter = rng.random(m) < rng.uniform(0, .6)
        z[clutter] += rng.uniform(.2, 1.5, clutter.sum())
        points = np.column_stack([xy, z])
        if trial % 5 == 0:
            points[:, 1] = points[:1, 1] + rng.normal(0, 1e-3, m)  # nearly collinear: level fallback
        if trial % 7 == 0 and m > 10:
            points[:, 2] = np.round(points[:, 2], 1)  # equal heights: the tie-breaking decides seeds and anchor
        if trial % 11 == 0 and m:
            points[rng.integers(0, m, 3)] = np.nan
        args = (rng.uniform(.05, .3), rng.uniform(.05, .4))
        expected = _reference_fit(points, *args, monkeypatch=monkeypatch)
        plane, fitted = geometry_utils.fit_ground_plane(points, *args, return_fitted=True)
        assert fitted == expected[1] and (plane is None) == (expected[0] is None)
        if plane is not None:
            if fitted:  # least squares: to rounding
                np.testing.assert_allclose(plane, expected[0], rtol=0, atol=1e-9)
            else:  # the level fallback is computed exactly
                np.testing.assert_array_equal(plane, expected[0])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # the NumPy reference overflows on 1e300, as intended
def test_ground_plane_fit_falls_back_for_coordinates_beyond_integer_cells(monkeypatch):
    points = np.array([[1e300, 0., 0.], [0., 1., 0.], [1., 0., 0.], [1., 1., 0.]])
    assert K.fit_ground_plane(points, .15, .25, .5, 3) is None
    expected = _reference_fit(points, .15, .25, monkeypatch=monkeypatch)
    actual = geometry_utils.fit_ground_plane(points, .15, .25, return_fitted=True)
    assert actual[1] == expected[1]
    np.testing.assert_array_equal(actual[0], expected[0])
    assert K.fit_ground_plane(np.zeros((0, 3)), .15, .25, .5, 3) == (None, False)


def _with_and_without_kernels(monkeypatch, fn, *args, **kwargs):
    compiled = fn(*args, **kwargs)
    monkeypatch.setattr(native, "kernels", None)
    try:
        return compiled, fn(*args, **kwargs)
    finally:
        monkeypatch.undo()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # NaN readings in the NumPy reference, as intended
def test_sparse_depth_fill_is_bit_identical(monkeypatch):
    rng = np.random.default_rng(11)
    for shape in [(1, 1), (1, 9), (9, 1), (61, 97), (140, 70)]:  # 140 rows: more than one band of rows
        for density in (0.0, 0.03, 0.5, 1.0):
            for radius in (1, 2, 5, 200):  # a window wider than the image
                depth = np.where(rng.random(shape) < density, rng.uniform(.1, 50, shape), 0.0)
                special = rng.random(shape) < .03
                depth[special] = rng.choice([np.nan, np.inf, -np.inf, -1.0], special.sum())
                compiled, reference = _with_and_without_kernels(monkeypatch, geometry_utils.fill_sparse_depth, depth, radius)
                assert compiled.dtype == reference.dtype and compiled.shape == reference.shape
                np.testing.assert_array_equal(compiled, reference)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_rasterization_and_occlusion_are_bit_identical(monkeypatch):
    rng = np.random.default_rng(12)
    for w, h, f in ((97, 61, 80.0), (320, 240, 250.0)):
        points = np.column_stack([rng.uniform(-20, 20, 8000), rng.uniform(-5, 5, 8000), rng.uniform(-2, 30, 8000)])
        points[:300] = points[300:600] * [1, 1, 1.001]  # densely sampled surfaces for keep_dense_surfaces
        points[rng.integers(0, 8000, 20)] = np.nan
        camera = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        us, vs, z = rng.integers(0, w, 3000), rng.integers(0, h, 3000), rng.uniform(.3, 30, 3000)
        z[:3] = [np.nan, np.inf, 1e-9]
        us[3:8], vs[3:8] = us[8], vs[8]  # several points on one pixel
        for grid in (1, 3):
            for radius in (0.0, .05, .3):
                compiled, reference = _with_and_without_kernels(
                    monkeypatch, geometry_utils.rasterize_depth, points, camera, w, h, splat_radius_m=radius, occlusion_grid_px=grid)
                assert compiled.dtype == reference.dtype and compiled.shape == reference.shape
                np.testing.assert_array_equal(compiled, reference)
                for keep in (False, True):
                    compiled, reference = _with_and_without_kernels(
                        monkeypatch, geometry_utils.occlusion_visible, us, vs, z, f, w, h, radius_m=radius, max_px=8,
                        gap_m=.3, grid_px=grid, keep_dense_surfaces=keep)
                    np.testing.assert_array_equal(compiled, reference)
    with pytest.raises(IndexError):
        K.depth_image(np.array([5]), np.array([0]), np.array([1.0]), 5, 5)


@pytest.mark.parametrize("order", ["original", "shuffled", "overlapping", "empty"])
def test_native_mask_span_decode_and_bounds_match_reference(order):
    from semantic_mapping.dense_cloud_io import (
        DEFAULT_LIMITS, _decode_mask_and_box, _decode_mask_reference, _mask_box,
        mask_runs_array,
    )
    rng = np.random.default_rng(123)
    mask = rng.random((43, 53)) > .75
    runs = mask_runs_array(mask)
    if order == "shuffled":
        rng.shuffle(runs)
    elif order == "overlapping":
        runs = np.vstack([runs, [[0, 60], [50, 18], [52, 1], [100, 1]]])
    elif order == "empty":
        runs = np.empty((0, 2), dtype=np.int64)
    expected = _decode_mask_reference(runs, mask.size).reshape(mask.shape)
    actual, bounds = K.decode_mask_spans(runs, mask.size, mask.shape[1])
    np.testing.assert_array_equal(actual.reshape(mask.shape), expected)
    np.testing.assert_array_equal(bounds, _mask_box(expected))
    actual_mask, actual_box = _decode_mask_and_box(runs, mask.shape[1], mask.shape[0], DEFAULT_LIMITS)
    np.testing.assert_array_equal(actual_mask, expected)
    np.testing.assert_array_equal(actual_box, bounds)


def test_native_mask_spans_validate_overflow_and_shape():
    for runs in (np.array([[1, np.iinfo(np.int64).max]], dtype=np.int64),
                 np.array([[0, 0]], dtype=np.int64), np.array([[-1, 2]], dtype=np.int64),
                 np.array([[0., 2.]]), np.array([0, 2], dtype=np.int64)):
        with pytest.raises(ValueError):
            K.decode_mask_spans(runs, 20, 5)
    with pytest.raises(ValueError):
        K.decode_mask_spans(np.empty((0,2), dtype=np.int64), 20, 7)


def _projection_reference(points, poses, intrinsics, sizes):
    u = np.full((len(poses), len(points)), -1, dtype=np.int32)
    v = u.copy()
    depth = np.zeros(u.shape)
    for i, (pose, (fx, fy, cx, cy), (w, h)) in enumerate(zip(poses, intrinsics, sizes)):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            cam = (points - pose[:3, 3]) @ pose[:3, :3]
            z = cam[:, 2]
            x, y = np.round(fx * cam[:, 0] / z + cx), np.round(fy * cam[:, 1] / z + cy)
        valid = (z > 1e-6) & np.isfinite(z) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        u[i, valid], v[i, valid], depth[i, valid] = x[valid], y[valid], z[valid]
    return u, v, depth


@pytest.fixture(params=["cpu", "cuda"])
def projector(request):
    if not hasattr(K, "project_pinhole_cpu"):
        pytest.skip("older native kernel build")
    if request.param == "cpu":
        return K.project_pinhole_cpu
    if not K.CUDA_COMPILED or not K.cuda_projection_available():
        pytest.skip("CUDA projection unavailable")
    workspace = K.CudaProjectionWorkspace()
    return workspace.project


def test_projection_inverts_pose_and_rounds_ties_to_even(projector):
    # Camera (x,y,z) is world (z+1,x+2,y+3). The first two land
    # exactly on the left and right half-pixel limits of a 5-column image.
    pose = np.array([[0., 0., 1., 1.], [1., 0., 0., 2.], [0., 1., 0., 3.], [0., 0., 0., 1.]])
    points = np.array([[3., .75, 4.], [3., 3.25, 3.], [3., 2., 1.],
                       [0., 2., 3.], [1., 2., 3.], [3., 3.26, 3.]])
    u, v, z = projector(points, pose[None], np.array([[4., 2., 2., 1.5]]),
                        np.array([[5, 4]], dtype=np.int32))
    np.testing.assert_array_equal(u, [[0, 4, 2, -1, -1, -1]])
    np.testing.assert_array_equal(v, [[2, 2, 0, -1, -1, -1]])
    np.testing.assert_array_equal(z, [[2., 2., 2., 0., 0., 0.]])


def test_batched_projection_matches_reference_and_reuses_buffers(projector):
    rng = np.random.default_rng(72)
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    angle = .31
    poses[1, :3, :3] = [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                        [-np.sin(angle), 0, np.cos(angle)]]
    poses[1:, :3, 3] = rng.normal(size=(3, 3))
    intrinsics = np.array([[1, 1, 2, 2], [500, 600, 480, 320], [650, 600, 400, 300], [1, 1, 2, 2]], float)
    sizes = np.array([[5, 5], [960, 640], [800, 600], [5, 5]], np.int32)
    special = np.array([[.5, 1.5, 1], [-2.5, -2.5, 1], [2.5, 2.5, 1], [0, 0, 1e-6],
                        [0, 0, np.nextafter(1e-6, np.inf)], [0, 0, -1], [np.nan, 0, 1],
                        [0, np.inf, 1], [0, 0, -np.inf], [1e308, 1e308, 1]])
    points = np.concatenate([special, rng.normal(size=(4096, 3)) * [5, 5, 10]])
    # Grow, shrink and repeat the same instance; camera and point order stay fixed.
    for n, c in [(10, 1), (len(points), 4), (37, 2), (0, 4), (10, 0), (len(points), 4)]:
        args = points[:n], poses[:c], intrinsics[:c], sizes[:c]
        expected, actual = _projection_reference(*args), projector(*args)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        np.testing.assert_allclose(actual[2], expected[2], atol=1e-12, rtol=1e-12)
        assert actual[0].dtype == actual[1].dtype == np.int32
        assert actual[2].dtype == np.float64


def test_batched_projection_rejects_invalid_inputs(projector):
    points, poses = np.ones((4, 3)), np.eye(4)[None]
    intrinsics, sizes = np.array([[1., 1., 2., 2.]]), np.array([[5, 5]], np.int32)
    malformed = poses.copy()
    malformed[0, 0, 0] = 2
    nonhomogeneous = poses.copy()
    nonhomogeneous[0, 3, 0] = 1
    for args in [(points[:, :2], poses, intrinsics, sizes), (points, malformed, intrinsics, sizes),
                 (points, nonhomogeneous, intrinsics, sizes), (points, poses, intrinsics * 0, sizes),
                 (points, poses, intrinsics, sizes * 0), (points, poses, intrinsics, sizes.astype(float))]:
        with pytest.raises(ValueError):
            projector(*args)
    np.testing.assert_array_equal(projector(points, poses, intrinsics, sizes)[0], np.full((1, 4), 3))


@pytest.mark.parametrize("radius", [0., .05, .5])
def test_compact_annotation_projection_parity(radius, monkeypatch):
    if not hasattr(K, "project_annotation_cpu"):
        pytest.skip("older native kernel build")
    rng = np.random.default_rng(97)
    points = rng.normal(size=(6000, 3)) * [3., 2., 5.]
    points = np.vstack((points, [[0., 0., 1.], [0., 0., 2.], [.01, 0., 3.], [0., 0., -1.],
                                 [0., 0., 1e-6], [np.nan, 0., 1.], [0., np.inf, 1.]]))
    mapping = np.arange(len(points), dtype=np.int64)
    mapping[::5] = -1  # rejected geometry cannot be an occluder
    pose = np.eye(4)
    angle = .42
    pose[:3, :3] = [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
    pose[:3, 3] = [.1, -.2, .3]
    fx, fy, cx, cy, w, h = 110., 109., 80., 60., 160, 120
    ref_u, ref_v, ref_z = _projection_reference(points, pose[None], np.array([[fx, fy, cx, cy]]), np.array([[w,h]]))
    valid = np.flatnonzero((mapping >= 0) & (ref_u[0] >= 0))
    u, v, z = ref_u[0,valid], ref_v[0,valid], ref_z[0,valid]
    pixel = v*w+u
    nearest = np.full(w*h, np.inf)
    np.minimum.at(nearest,pixel,z)
    monkeypatch.setattr(native,"kernels",None)
    splat = geometry_utils.splat_depth_buffer(u,v,z,max(fx,fy),w,h,radius,8)
    expected_visible = (z <= nearest[pixel]+.05) & (z <= splat[pixel]+.3)
    actual = K.project_annotation_cpu(points,mapping,pose,fx,fy,cx,cy,w,h,radius,8,.05,.3)
    for a,b in zip(actual[:3],(valid,v,u)):
        np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(actual[3],z,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(actual[4],nearest[pixel],atol=1e-12,rtol=1e-12)
    np.testing.assert_array_equal(actual[5],expected_visible)
    assert actual[5].dtype == np.bool_
    empty = K.project_annotation_cpu(points,np.full_like(mapping,-1),pose,fx,fy,cx,cy,w,h,radius,8,.05,.3)
    assert all(x.shape == (0,) for x in empty)


@pytest.mark.parametrize("unknown", [-1,0])
def test_four_camera_vote_native_matches_reference(unknown):
    from semantic_mapping.multi_camera import vote_labels
    if not hasattr(K,"vote_camera_labels_cpu"):
        pytest.skip("older native kernel build")
    rng = np.random.default_rng(33)
    for k in range(5):
        for n in (0,1,7,10000):
            ids = rng.integers(-1,7,size=(k,n),dtype=np.int32)
            weights = rng.uniform(-.1,1.,size=ids.shape).astype(np.float32)
            if n >= 7 and k >= 2:
                # Equal score, identical label, unknown, and non-finite weights.
                ids[:2,:4] = [[1,2,unknown,3],[2,2,1,4]]
                weights[:2,:4] = [[.5,.1,.99,np.nan],[.5,.2,.1,np.inf]]
            expected = vote_labels(ids,weights,unknown,use_native=False)
            actual = K.vote_camera_labels_cpu(ids,weights,unknown)
            for a,b in zip(actual,expected):
                np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize("radius,max_px", [(0.,8),(.05,0),(.05,8),(.5,8)])
def test_cuda_compact_annotation_matches_cpu(radius, max_px):
    if not getattr(K,"CUDA_COMPILED",False) or not hasattr(K,"CudaAnnotationWorkspace") or not K.cuda_projection_available():
        pytest.skip("CUDA annotation unavailable")
    rng = np.random.default_rng(287)
    xyz = np.vstack(([[0,0,1], [0,0,2], [.5,.5,1], [0,0,-1], [0,0,1e-6],
                      [np.nan,0,1], [0,np.inf,1]], rng.normal(size=(10000,3))*[2,2,4]))
    poses = np.repeat(np.eye(4)[None],4,axis=0)
    angle = .36
    poses[1,:3,:3] = [[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]]
    poses[1:,:3,3] = rng.normal(size=(3,3))
    intrinsics = np.array([[1,1,4,4],[180,120,80,60],[130,140,90,70],[240,250,100,60]],float)
    sizes = np.array([[9,9],[160,120],[180,140],[200,120]],np.int32)
    mapping = np.arange(len(xyz),dtype=np.int64)
    mapping[::3] = -1
    workspace = K.CudaAnnotationWorkspace()
    old = None
    for n,c,exclude in [(10,1,False),(len(xyz),4,False),(60,2,True),(0,4,False),(10,0,False),(len(xyz),4,False)]:
        selected_map = np.full(n,-1,np.int64) if exclude else mapping[:n]
        args = xyz[:n],selected_map,poses[:c],intrinsics[:c],sizes[:c],radius,max_px,.05,.3
        actual = workspace.project(*args)
        expected = [K.project_annotation_cpu(xyz[:n],selected_map,poses[i],*intrinsics[i],*sizes[i],radius,max_px,.05,.3)
                    for i in range(c)]
        assert len(actual) == len(expected)
        for a,e in zip(actual,expected):
            for aa,ee in zip(a,e):
                np.testing.assert_array_equal(aa,ee)
        assert workspace.last_timing["projected_points"] == sum(len(a[0]) for a in actual)
        if old is None:
            old = actual[0][0], actual[0][0].copy()
        else:
            np.testing.assert_array_equal(*old)  # returned arrays never alias reusable staging


def test_cuda_annotation_rejects_invalid_input():
    if not getattr(K,"CUDA_COMPILED",False) or not hasattr(K,"CudaAnnotationWorkspace") or not K.cuda_projection_available():
        pytest.skip("CUDA annotation unavailable")
    workspace = K.CudaAnnotationWorkspace()
    points = np.ones((4,3))
    mapping = np.arange(4,dtype=np.int64)
    poses,intrinsics,sizes = np.eye(4)[None],np.array([[1.,1.,2.,2.]]),np.array([[5,5]],np.int32)
    malformed = poses.copy(); malformed[0,0,0] = 2.
    for args in [(points,mapping[:-1],poses,intrinsics,sizes,0.,8,.05,.3),
                 (points,mapping,malformed,intrinsics,sizes,0.,8,.05,.3),
                 (points,mapping,poses,intrinsics,sizes*0,0.,8,.05,.3),
                 (points,mapping,poses,intrinsics,sizes,-1.,8,.05,.3)]:
        with pytest.raises(ValueError):
            workspace.project(*args)
    result = workspace.project(points,mapping,poses,intrinsics,sizes,0.,8,.05,.3)
    np.testing.assert_array_equal(result[0][0],mapping)


def test_packed_mask_encoder_and_canonicalization():
    if not hasattr(K,"encode_mask_spans"):
        pytest.skip("older kernel build")
    from semantic_mapping.dense_cloud_io import mask_runs_array
    rng = np.random.default_rng(51)
    for mask in [np.zeros((5,8),bool),np.ones((5,8),bool),rng.random((70,120)) > .5]:
        for view in [mask,mask[:,::-1],mask.T]:
            expected = mask_runs_array(view).astype(np.uint32)
            actual = K.encode_mask_spans(view)
            np.testing.assert_array_equal(actual,expected)
            assert actual.dtype == np.uint32
            reversed_runs = expected[::-1].astype(np.int64)
            np.testing.assert_array_equal(K.canonical_mask_spans(reversed_runs,view.size),expected)
    # Unaligned image tail and noncanonical bool byte views remain nonzero=true.
    raw = np.array([[0,2,0,255,1,0,128,0,0,1,2]],np.uint8).view(bool)
    np.testing.assert_array_equal(K.encode_mask_spans(raw),mask_runs_array(raw).astype(np.uint32))
    np.testing.assert_array_equal(K.canonical_mask_spans(np.array([[4,3],[1,3],[3,4]],np.int64),10),[[1,6]])
    for runs in [[[1,0]], [[-1,2]], [[9,2]], [[0,2**63-1]]]:
        with pytest.raises(ValueError):
            K.canonical_mask_spans(np.array(runs,np.int64),10)


def test_cuda_packed_membership_exact_and_independent_camera_fallback():
    if not getattr(K,"CUDA_COMPILED",False) or not hasattr(K,"CudaAnnotationWorkspace") or not K.cuda_projection_available():
        pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(61)
    poses = np.repeat(np.eye(4)[None],2,axis=0)
    intr = np.array([[2,2,4,4],[4,3,5,4]],float); sizes = np.array([[9,9],[11,8]],np.int32)
    points = np.vstack(([[0,0,1],[0,0,2],[.5,0,1]],rng.normal(size=(3000,3))*[2,2,3]))
    mapping = np.arange(len(points),dtype=np.int64); mapping[::7] = -1
    masks = [rng.random((9,9)) > .7 for _ in range(64)]
    masks[0][:] = False; masks[63][:] = True
    parts = [K.encode_mask_spans(m) for m in masks]
    runs = np.concatenate(parts); offsets = np.array([0]+list(np.cumsum([len(p) for p in parts])),np.uint32)
    workspace = K.CudaAnnotationWorkspace()
    args = points,mapping,poses,intr,sizes,.05,8,.05,.3
    result = workspace.project(*args,packed_masks=[(runs,offsets),None])
    plain = workspace.project(*args)
    for a,b in zip(result,plain):
        for aa,bb in zip(a[:6],b):
            np.testing.assert_array_equal(aa,bb)
    expected = np.zeros(len(result[0][0]),np.uint64)
    _,v,u,_,_,visible,bits = result[0]
    for i,mask in enumerate(masks):
        expected |= ((mask[v,u] & visible).astype(np.uint64) << np.uint64(i))
    np.testing.assert_array_equal(bits,expected)
    assert result[1][6] is None
    # Zero-length mask list, zero valid points, and malformed packed spans.
    empty = workspace.project(*args,packed_masks=[(np.empty((0,2),np.uint32),np.array([0,0],np.uint32)),None])
    assert not empty[0][6].any()
    for bad in [(np.array([[1,3],[2,3]],np.uint32),np.array([0,2],np.uint32)),
                (np.array([[80,2]],np.uint32),np.array([0,1],np.uint32)),
                (np.array([[0,1]],np.uint32),np.array([0,2],np.uint32))]:
        with pytest.raises(ValueError):
            workspace.project(*args,packed_masks=[bad,None])
    np.testing.assert_array_equal(result[0][6],expected)  # independent of reuse


def test_native_voxel_evidence_matches_conflict_and_score_reference():
    if not hasattr(K,"reduce_voxel_evidence"):
        pytest.skip("older kernel build")
    from semantic_mapping.dense_cloud import reduce_camera_voxel_evidence
    rng = np.random.default_rng(92)
    for n in (0,1,1000,50000):
        mapping = rng.integers(0,10000,size=n,dtype=np.int64)
        labels = rng.integers(0,5,size=n,dtype=np.int32)
        scores = rng.random(n,dtype=np.float32)
        actual = K.reduce_voxel_evidence(mapping,labels,scores,10000)
        expected = reduce_camera_voxel_evidence(mapping,labels,scores,10000)
        for a,b in zip(actual,expected):
            np.testing.assert_array_equal(a,b)
    actual = K.reduce_voxel_evidence(np.array([3,3,1,1,1,2],np.int64),np.array([1,2,4,4,0,0],np.int32),
                                  np.array([.9,.9,.2,.7,.8,.6],np.float32),4)
    np.testing.assert_array_equal(actual[0], [1])
    np.testing.assert_array_equal(actual[1], [4])
    np.testing.assert_array_equal(actual[2], np.array([.7], np.float32))


@pytest.mark.parametrize("accumulate", [False,True])
@pytest.mark.parametrize("wide", [False,True])
def test_native_voxel_index_exact_reference(accumulate,wide):
    if not hasattr(K,"prepare_voxel_scan"):
        pytest.skip("older native kernel build")
    rng = np.random.default_rng(70)
    xyz = rng.uniform(-10,10,(50000,3))
    xyz[100:120] = xyz[:20]  # first return, not centroid or latest duplicate
    xyz[:4] = [[0.,0.,0.],[-0.,0.,0.],[np.nan,0,0],[np.inf,0,0]]
    if wide:
        xyz[150:250,0] += 2**21
        xyz[250:350,0] -= 2**21
    old = dc._prepare_voxel_scan_reference(xyz[::3],np.empty((0,3),np.int64),np.empty((0,3)),.25,False,100000)
    expected = dc._prepare_voxel_scan_reference(xyz,old[0],old[1],.25,accumulate,100000)
    actual = K.prepare_voxel_scan(xyz,old[0],old[1],.25,accumulate,100000)
    for a,b in zip(actual,expected):
        np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(actual[1][actual[5][100:120]],expected[1][expected[5][100:120]])
    for a,b in zip(K.match_voxel_cells(old[0],actual[0]),dc._cell_match(old[0],actual[0],use_native=False)):
        np.testing.assert_array_equal(a,b)


def test_native_voxel_index_empty_boundaries_and_rejection():
    if not hasattr(K,"prepare_voxel_scan"):
        pytest.skip("older native kernel build")
    empty_cells = np.empty((0,3),np.int64);empty_points = np.empty((0,3))
    x = np.array([-2**20,-1.,np.nextafter(-1.,-np.inf),np.nextafter(-1.,np.inf),-0.,0.,np.nextafter(1.,-np.inf),
                1.,np.nextafter(1.,np.inf),2**20-1.,2**20],float)
    xyz = np.column_stack([x,np.zeros(len(x)),np.zeros(len(x))])
    for points in (np.empty((0,3)),np.full((5,3),np.nan),xyz):
        a = K.prepare_voxel_scan(points,empty_cells,empty_points,1.,False,100)
        b = dc._prepare_voxel_scan_reference(points,empty_cells,empty_points,1.,False,100)
        for aa,bb in zip(a,b):
            np.testing.assert_array_equal(aa,bb)
    with pytest.raises(ValueError,match="voxel index range"):
        K.prepare_voxel_scan(np.array([[2.**62,0,0]]),empty_cells,empty_points,1.,False,100)
    with pytest.raises(ValueError,match="no points were silently cropped"):
        K.prepare_voxel_scan(xyz,empty_cells,empty_points,1.,False,1)
    with pytest.raises(ValueError,match="sorted and unique"):
        K.prepare_voxel_scan(xyz,np.array([[1,0,0],[0,0,0]],np.int64),np.zeros((2,3)),1.,True,100)


@pytest.mark.parametrize("partial",[False,True])
def test_reused_grid_surface_graph_is_bit_exact(partial):
    if not getattr(K,"SURFACE_GRID_REUSE",False):
        pytest.skip("older native kernel build")
    rng = np.random.default_rng(11)
    points = _room(12000,seed=8)
    idx = np.arange(len(points),dtype=np.int64)
    if partial:
        normal_idx = np.sort(rng.choice(idx,len(idx)//3,replace=False))
        edge_idx = np.sort(rng.choice(idx,len(idx)//2,replace=False))
    else:
        normal_idx = edge_idx = idx
    normals = np.zeros_like(points);reliable = np.zeros(len(points),bool)
    args = points,normal_idx,edge_idx,.6,.45,18,np.cos(np.radians(30.)),.08,normals,reliable,4
    old = K.surface_graph(*args,reuse_grid=False)
    new = K.surface_graph(*args,reuse_grid=True,profile=True)
    for a,b in zip(old,new[:4]):
        np.testing.assert_array_equal(a,b)
    assert all(v >= 0 for v in new[4].values())


@pytest.mark.parametrize("kind",["random","ties","surface"])
def test_cuda_surface_full_graph_exact_cpu(kind):
    if not getattr(K,"CUDA_COMPILED",False) or not hasattr(K,"CudaSurfaceWorkspace") or not K.cuda_projection_available():
        pytest.skip("CUDA surface unavailable")
    rng = np.random.default_rng(66)
    if kind == "ties":
        points = np.array([(x,y,z) for x in range(-4,5) for y in range(-4,5) for z in range(-2,3)],float)*.1
        points = np.vstack((points,points[:10]))  # coincident coordinates/tied neighbors
    elif kind == "surface":
        points = _room(12000,seed=44)
    else:
        points = rng.uniform(-2,2,(10000,3))
    workspace = K.CudaSurfaceWorkspace()
    keep = None
    for n in [1,len(points),17,0,len(points)]:
        p = points[:n];idx = np.arange(n,dtype=np.int64)
        args = .4,.3,24,np.cos(np.radians(30.)),.04
        cpu = K.surface_graph(p,idx,idx,*args,np.zeros_like(p),np.zeros(n,bool),4,reuse_grid=True)
        gpu = workspace.graph(p,*args)
        for a,b in zip(cpu,gpu):
            np.testing.assert_array_equal(a,b)
        if keep is None:
            keep = gpu[0],gpu[0].copy()
        else:
            np.testing.assert_array_equal(*keep)
    for invalid in [(np.array([[np.nan,0,1]]),.4,.3,24,.9,.04),
                    (points,.4,.3,33,.9,.04),(points,-.4,.3,24,.9,.04)]:
        with pytest.raises(ValueError):
            workspace.graph(*invalid)


@pytest.mark.parametrize("radii", [(.25, .4), (.4, .25)])
@pytest.mark.skipif(not hasattr(K, "update_persistent_surface"), reason="persistent graph not built")
def test_persistent_graph_owns_exact_incremental_snapshots(monkeypatch, radii):
    """Retain, remove, move and add representatives; preserve old array owners."""
    import gc
    from dataclasses import replace

    cfg = dc.DenseCloudConfig(input_mode="scan", normal_radius=radii[0],
                              neighbor_radius=radii[1], min_region_voxels=3,
                              workers=2, max_neighbors=16)
    points = _surfaces(16000, 37)
    # Deterministic sorted voxel order, with a local movement, removal and addition.
    cells = np.floor(points/cfg.voxel_size).astype(np.int64)
    cells, first = dc._unique_cells(cells, return_index=True)
    points = points[first]
    keep = np.flatnonzero(~((points[:, 0] < .2) & (points[:, 1] < .5)))
    revised = points[keep].copy()
    revised[revised[:, 0] < .35, 2] += .012
    revised = np.vstack([revised, [[-1., 0., 0.], [-.9, 0., 0.]]])
    new_cells, order = dc._unique_cells(np.floor(revised/cfg.voxel_size).astype(np.int64), return_index=True)
    revised = revised[order]
    old, new = dc._cell_match(cells, new_cells, use_native=True)
    monkeypatch.setattr(native, "persistent_kernels", None)
    ref = dc.build_surface_graph(points, cfg)
    ref_next, ref_stats = dc.update_surface_graph(ref, old, new, revised, cfg)
    ref_components = dc.graph_components(ref_next, cfg)
    monkeypatch.setattr(native, "persistent_kernels", K)
    base = dc.build_surface_graph(points, cfg)
    saved = base.points
    np.testing.assert_array_equal(saved, points)
    assert base.owner is not None
    for arr in (base.points, base.normals, base.reliable, base.rows, base.cols, base.components):
        assert not arr.flags.writeable
    next_graph, stats = dc.update_surface_graph(base, old, new, revised, cfg)
    assert stats == ref_stats and stats["incremental"]
    for name in ("points", "normals", "reliable", "rows", "cols"):
        np.testing.assert_array_equal(getattr(next_graph, name), getattr(ref_next, name), err_msg=name)
    np.testing.assert_array_equal(next_graph.components, ref_components)
    same = np.arange(len(revised), dtype=np.int64)
    unchanged, stats = dc.update_surface_graph(next_graph, same, same, revised, cfg)
    assert unchanged.owner is next_graph.owner
    assert stats == {"incremental": True, "dirty_voxels": 0}
    changed_config = replace(cfg, min_region_voxels=4)
    rebuild, stats = dc.update_surface_graph(unchanged, same, same, revised, changed_config)
    assert not stats["incremental"] and rebuild.owner is not unchanged.owner
    np.testing.assert_array_equal(rebuild.components, dc._surface_components(
        len(revised), rebuild.rows, rebuild.cols, changed_config))
    with pytest.raises(ValueError):
        dc.update_surface_graph(next_graph, same[::-1], same, revised, cfg)
    del base
    gc.collect()
    np.testing.assert_array_equal(saved, points)


@pytest.mark.skipif(not hasattr(K, "update_persistent_surface"), reason="persistent graph not built")
def test_persistent_graph_signed_zero_is_not_aliased(monkeypatch):
    monkeypatch.setattr(native, "persistent_kernels", K)
    cfg = dc.DenseCloudConfig(input_mode="scan")
    points = np.array([[0., 0., 0.], [.1, 0., 0.]])
    old = dc.build_surface_graph(points, cfg)
    revised = points.copy()
    revised[0, 0] = -0.
    indices = np.arange(len(points), dtype=np.int64)
    new, stats = dc.update_surface_graph(old, indices, indices, revised, cfg)
    assert stats["incremental"] and stats["dirty_voxels"] == 0
    assert not np.signbit(old.points[0, 0]) and np.signbit(new.points[0, 0])
    assert old.owner is not new.owner


@pytest.mark.skipif(not hasattr(K, "update_persistent_surface"), reason="persistent graph not built")
def test_native_stable_region_and_evidence_remap(monkeypatch):
    rng = np.random.default_rng(38)
    cfg = dc.DenseCloudConfig(input_mode="scan")
    pipeline = dc.DenseCloudPipeline(cfg)
    pipeline._next_region = 100
    for count in (0, 1, 30, 4000):
        if count:
            components = rng.integers(-1, min(count, 15), count, dtype=np.int32)
            previous = rng.integers(-1, 15, count, dtype=np.int32)
        else:
            components = previous = np.empty(0, np.int32)
        monkeypatch.setattr(native, "persistent_kernels", None)
        expected, expected_next = pipeline._stable_regions(components, previous)
        actual, actual_next = K.assign_stable_regions(components, previous, 100)
        np.testing.assert_array_equal(actual, expected)
        assert actual_next == expected_next
    with pytest.raises(OverflowError):
        K.assign_stable_regions(np.array([0], np.int32), np.array([-1], np.int32), 2**31-1)
    actual = K.remap_voxel_metadata(4, [0, 2], [1, 3], [0, 3],
        [11, 12, 13], [5, 6, 7], [2, 3, 4], [.7, .8, .9], [1., 3., 8.], 14, 10., 4.)
    expected = ([14, 11, -1, 14], [-1, 5, -1, 7], [0, 0, 0, 4],
                np.array([0, 0, 0, .9], np.float32), [-np.inf, 1., -np.inf, 8.])
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
        assert a.flags.writeable
    with pytest.raises(ValueError):
        K.remap_voxel_metadata(4, [0], [4], [0], [11], [5], [2], [.7], [1.], 14, 10., 4.)


@pytest.mark.skipif(not hasattr(K, "update_persistent_surface"), reason="persistent graph not built")
def test_persistent_bridge_deletion_splits_and_restoration_merges(monkeypatch):
    monkeypatch.setattr(native, "persistent_kernels", K)
    cfg = dc.DenseCloudConfig(input_mode="scan", neighbor_radius=.11,
                              normal_radius=.11, min_region_voxels=2)
    # An unreliable-normal chain whose graph depends on a single bridge voxel.
    points = np.column_stack([np.arange(101)*.1, np.zeros((101, 2))])
    base = dc.build_surface_graph(points, cfg)
    np.testing.assert_array_equal(base.components, np.zeros(101))
    kept = np.flatnonzero(np.arange(101) != 50)
    indices = np.arange(len(kept), dtype=np.int64)
    split, stats = dc.update_surface_graph(base, kept, indices, points[kept], cfg)
    assert stats["incremental"]
    np.testing.assert_array_equal(split.components, np.repeat([0, 1], 50))
    pipeline = dc.DenseCloudPipeline(cfg)
    pipeline._next_region = 2
    region, pipeline._next_region = pipeline._stable_regions(split.components, np.ones(100, np.int32))
    np.testing.assert_array_equal(region, np.repeat([1, 2], 50))
    merged, stats = dc.update_surface_graph(split, indices, kept, points, cfg)
    assert stats["incremental"]
    np.testing.assert_array_equal(merged.components, base.components)
    old_regions = np.full(101, -1, np.int32)
    old_regions[kept] = region
    result, next_region = pipeline._stable_regions(merged.components, old_regions)
    np.testing.assert_array_equal(result, np.ones(101))
    assert next_region == 3


@pytest.mark.skipif(not hasattr(K, "update_persistent_surface"), reason="persistent graph not built")
def test_persistent_full_graph_retains_shared_grid_coordinate_range(monkeypatch):
    cfg = dc.DenseCloudConfig(input_mode="scan", normal_radius=.1, neighbor_radius=1.)
    points = np.array([[1.e17, 0., 0.]])
    monkeypatch.setattr(native, "persistent_kernels", None)
    reference = dc.build_surface_graph(points, cfg)
    monkeypatch.setattr(native, "persistent_kernels", K)
    actual = dc.build_surface_graph(points, cfg)
    np.testing.assert_array_equal(actual.points, reference.points)
    np.testing.assert_array_equal(actual.normals, reference.normals)
    np.testing.assert_array_equal(actual.reliable, reference.reliable)


@pytest.mark.skipif(not hasattr(K, "advance_persistent_map"), reason="native persistent map not built")
def test_native_map_transaction_ownership_rollback_and_corrected_evidence(monkeypatch):
    import gc

    config = dc.DenseCloudConfig(input_mode="scan", voxel_size=.1,
                                 min_region_voxels=1, label_ttl_sec=2.,
                                 max_map_voxels=4)

    def run(enabled):
        monkeypatch.setattr(native, "persistent_state", enabled)
        p = dc.DenseCloudPipeline(config)
        p.update(np.array([[.03, 0, 1.], [.13, 0, 1.], [.14, 0, 1.]]), 1., capture_id=10)
        p.semantic[:] = 1
        p.confidence[:] = .8
        p.label_stamp[:] = 1.
        first = p._native_map
        saved_evidence = p.semantic
        if enabled:
            assert first is not None
            assert np.shares_memory(p.semantic, first.arrays()[3])
            assert p.semantic.flags.writeable and not p.cells.flags.writeable
            assert not p.capture_ids.flags.writeable
            assert not p._input_map.flags.writeable
        # Evidence provided by an older caller replacing the entire array
        # must not get lost when a subsequent native transaction advances.
        p.semantic = p.semantic.copy()
        p.semantic[1] = 2
        p.update(np.array([[.23, 0, 1.], [np.nan, 0, 1.]]), 2., capture_id=11)
        np.testing.assert_array_equal(p.semantic, [1, 2, 0])
        snapshot = p._native_map
        before = p.result()
        with pytest.raises(ValueError, match="max_map_voxels"):
            p.update(np.array([[1., 0, 1.], [2., 0, 1.]]), 2.5)
        assert p._native_map is snapshot
        np.testing.assert_array_equal(p.result().map_semantic_ids, before.map_semantic_ids)
        # Nontrivial correction; translate one capture into a previously
        # measured cell. Strong prior evidence must win the collision.
        delta = np.eye(4)
        delta[0, 3] = -.1
        assert p.apply_pose_corrections({11: delta})
        if enabled:
            assert p._native_map is not snapshot
            assert p._native_map.graph is p._surface.owner
            assert np.shares_memory(p.semantic, p._native_map.arrays()[3])
        p.update(np.empty((0, 3)), 4.1, capture_id=12)
        np.testing.assert_array_equal(p.semantic, np.zeros(len(p.cells)))
        assert p.stamp == 4.1
        del first
        gc.collect()
        np.testing.assert_array_equal(saved_evidence, [1, 1])
        return p

    ref, actual = run(False), run(True)
    for name in ("cells", "points", "capture_ids", "regions", "semantic", "confidence", "label_stamp", "_input_map"):
        np.testing.assert_array_equal(getattr(ref, name), getattr(actual, name), err_msg=name)
    assert ref._next_region == actual._next_region


@pytest.mark.skipif(not hasattr(K, "advance_persistent_map"), reason="retained grid/forest not built")
def test_retained_forest_and_grid_match_full_reconciliation(monkeypatch):
    monkeypatch.setattr(native, "persistent_state", True)
    cfg = dc.DenseCloudConfig(input_mode="scan", neighbor_radius=.11, normal_radius=.11,
                              min_region_voxels=2)
    # Split a large chain in the middle. Other retained tree edges must
    # still be usable, without incorrectly carrying the deleted bridge.
    points = np.column_stack([np.arange(201)*.1, np.zeros((201, 2))])
    indices = np.arange(len(points), dtype=np.int64)
    kept = indices[indices != 100]
    new = np.arange(len(kept), dtype=np.int64)
    base = dc.build_surface_graph(points, cfg)
    split, stats = dc.update_surface_graph(base, kept, new, points[kept], cfg)
    assert stats["incremental"] and split.timing["grid_retained"] == 200
    assert split.timing["local_components"] and split.timing["component_forest_retained"] > 150
    np.testing.assert_array_equal(split.components, np.repeat([0, 1], 100))
    merged, stats = dc.update_surface_graph(split, new, kept, points, cfg)
    assert stats["incremental"] and merged.timing["local_components"]
    np.testing.assert_array_equal(merged.components, np.zeros(201))
    monkeypatch.setattr(native, "persistent_state", False)
    legacy = dc.build_surface_graph(points, cfg)
    legacy_split, _ = dc.update_surface_graph(legacy, kept, new, points[kept], cfg)
    legacy_merged, _ = dc.update_surface_graph(legacy_split, new, kept, points, cfg)
    for a, b in ((split, legacy_split), (merged, legacy_merged)):
        for field in ("points", "normals", "reliable", "rows", "cols", "components"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


@pytest.mark.skipif(not hasattr(K, "CudaPersistentWorkspace") or not K.cuda_projection_available(),
                    reason="CUDA persistent workspace unavailable")
@pytest.mark.parametrize("gpu_halo", [False, True])
def test_cuda_persistent_dirty_graph_matches_cpu_exactly(gpu_halo):
    cfg = dc.DenseCloudConfig(input_mode="scan", normal_radius=.31, neighbor_radius=.19,
                              min_region_voxels=2, max_neighbors=24, workers=2)
    rng = np.random.default_rng(53)
    # Three spatially separated groups, including negative cells; insert,
    # remove and move local representatives while retaining their other rows.
    points = np.vstack([rng.uniform(0, 1, (1000, 3)) + [5*i-5, -1., 0.]
                        for i in range(3)])
    order = np.lexsort(points.T[::-1]); points = points[order]
    changed = points.copy(); changed[700:730, 2] += .025
    kept = np.flatnonzero(np.arange(len(points)) != 30)
    newer = np.vstack([changed[kept], [[15., 0., 0.]]])
    a = np.arange(len(points),dtype=np.int64)[:0]
    indices = np.arange(len(kept),dtype=np.int64)
    args = (*dc._surface_options(cfg), .5, True)
    accelerator = K.CudaPersistentWorkspace(gpu_halo=gpu_halo)
    ref = K.update_persistent_surface(None,points,a,a,*args,None,False)
    gpu = K.update_persistent_surface(None,points,a,a,*args,accelerator,True)
    for old,new,matches_old,matches_new in ((points,newer,kept,indices),
                                           (newer,points,indices,kept)):
        ref = K.update_persistent_surface(ref[0],new,matches_old,matches_new,*args,None,False)
        gpu = K.update_persistent_surface(gpu[0],new,matches_old,matches_new,*args,accelerator,True)
        assert ref[1:3] == gpu[1:3] and gpu[3]["used_gpu"]
        assert gpu[3]["gpu_device_capacity_bytes"] > 0 and gpu[3]["gpu_download_bytes"] > 0
        for expected,actual in zip(ref[0].arrays(),gpu[0].arrays()):
            np.testing.assert_array_equal(actual,expected)
        if gpu_halo:
            assert gpu[3]["gpu_halo_ms"] > 0
    # Wider CPU neighborhoods keep their exact semantics with no GPU truncation.
    wide = list(args); wide[2] = 40
    fallback = K.update_persistent_surface(None,points,a,a,*wide,accelerator,True)
    expected = K.update_persistent_surface(None,points,a,a,*wide,None,False)
    assert not fallback[3]["used_gpu"]
    for a,b in zip(fallback[0].arrays(),expected[0].arrays()):
        np.testing.assert_array_equal(a,b)


@pytest.mark.skipif(not getattr(K, "PERSISTENT_GEOMETRY_ACCELERATOR", False), reason="edge runs not built")
def test_cpu_edge_run_remap_keeps_exact_rows_and_splits():
    points = np.column_stack([np.arange(601)*.1,np.zeros((601,2))])
    a = np.arange(len(points),dtype=np.int64)
    kept = a[a != 300]
    opts = (.11,.11,8,.9,.05,2,2,.5,True)
    legacy = K.update_persistent_surface(None,points,a[:0],a[:0],*opts,None,False)
    compact = K.update_persistent_surface(None,points,a[:0],a[:0],*opts,None,True)
    legacy = K.update_persistent_surface(legacy[0],points[kept],kept,a[:-1],*opts,None,False)
    compact = K.update_persistent_surface(compact[0],points[kept],kept,a[:-1],*opts,None,True)
    assert compact[3]["edge_runs_retained"] > 500
    for x,y in zip(legacy[0].arrays(),compact[0].arrays()):
        np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(compact[0].arrays()[-1],np.repeat([0,1],300))
