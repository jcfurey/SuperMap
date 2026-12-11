"""Analytical layer, ground and overlap checks shared by CPU and CUDA membership."""
import numpy as np
import pytest

from semantic_mapping import native
from semantic_mapping.dense_cloud import CameraLabels, DenseCloudConfig, DenseCloudPipeline
from semantic_mapping.types import CameraIntrinsics, Detection2D


@pytest.mark.parametrize("use_native", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_mask_slots_visibility_and_conflicts(monkeypatch, use_native, packed):
    if use_native and not hasattr(native.annotation_kernels, "camera_mask_evidence"):
        pytest.skip("native mask evidence not installed")
    monkeypatch.setattr(native, "native_mask_evidence", use_native)
    # Point 0 is isolated noise. Gaps of exactly 0.5 m between 1,2,3
    # keep one supported layer. A more distant point and a bad depth
    # measurement must never add votes to the near layer.
    depth = np.array([1., 3., 3.5, 4., 10., 3.])
    i = np.arange(len(depth))
    xyz = np.column_stack((i*depth, np.zeros_like(i), depth))
    p = DenseCloudPipeline(DenseCloudConfig(mask_depth_gap=.5, mask_depth_gap_ratio=0.,
                                           ground_exclusion=False, min_region_voxels=1))
    p.update(xyz, 1.)
    full = np.ones((1, 12), bool)[:, ::2]  # non-contiguous host mask
    other = (i == 2)[None, :]
    box = np.array([0., 0., 6., 1.])
    detections = [Detection2D(box, "ignored", .49, full)] * 61
    detections += [Detection2D(box, "chair", .5, full), Detection2D(box, "table", .8, other),
                   Detection2D(box, "chair", .9, full)]
    measured = depth[None, :].copy()
    measured[0, -1] = np.nan
    camera = CameraLabels(1., CameraIntrinsics(1., 1., 0., 0., 6, 1), np.eye(4), detections, measured)
    projection = (i, np.zeros_like(i), i, depth, depth, np.ones(6, bool))
    if packed:
        bits = np.full(6, (1 << 61) | (1 << 63), np.uint64)
        bits[2] |= np.uint64(1 << 62)
        projection += (bits,)
    result = p.annotate(camera, _projection=projection)
    assert result.labels == {0: "unknown", 1: "chair", 2: "table"}
    assert result.semantic_ids.tolist() == [0, 1, 0, 1, 0, 0]
    np.testing.assert_array_equal(result.confidence, np.array([0, .9, 0, .9, 0, 0], np.float32))
    assert result.camera_visible.tolist() == [True] * 5 + [False]


@pytest.mark.skipif(not hasattr(native.kernels, "camera_mask_evidence"), reason="native mask evidence unavailable")
@pytest.mark.parametrize("below", [False, True])
def test_ground_clearance_needs_three_supported_points(below):
    height = np.nextafter(.125, 0.) if below else .125
    xyz = np.array([(x, y, 0.) for x in range(4) for y in range(4)]
                   + [(0., 0., 1.), (1., 0., 1.), (0., 1., height)])
    n = len(xyz)
    i = np.arange(n)
    args = (xyz, i, n, i, np.zeros_like(i), i, np.ones(n), np.ones(n, bool), None,
            [(0, 1, 1., np.ones((1, n), bool), (0, 1, 0, n))], [0., 0., 2.], n, 1, 0, .125, .25, 0., 0., 3)
    ids, _, _, _ = native.kernels.camera_mask_evidence(*args)
    np.testing.assert_array_equal(ids, i if below else i[-3:])


@pytest.mark.skipif(not hasattr(native.kernels, "camera_mask_evidence"), reason="native mask evidence unavailable")
def test_mask_shapes_indices_and_packed_bit_bounds():
    args = [np.zeros((1, 3)), [0], 1, [0], [0], [0], [1.], [True], [1],
            [(0, 1, .9, None, None)], [0., 0., 0.], 1, 1, 0, .125, .25, .5, 0., 3]
    for index, value in [(3, [-1]), (4, [1]), (5, [2]), (6, [np.nan]), (7, []),
                         (8, [1, 1]), (9, [(64, 1, .9, None, None)])]:
        with pytest.raises(ValueError):
            native.kernels.camera_mask_evidence(*args[:index], value, *args[index+1:])
    args[8:10] = [None, [(0, 1, .9, np.ones((2, 1), bool), None)]]
    with pytest.raises(ValueError):
        native.kernels.camera_mask_evidence(*args)
