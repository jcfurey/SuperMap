"""N4.1 object-specific native/reference parity, including provenance and gates."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from semantic_mapping import association, geometric_consistency as gc, geometry_utils as gu, native
from semantic_mapping.object_map import ObjectMap, voxel_downsample_indices

K = native.object_kernels
pytestmark = pytest.mark.skipif(not hasattr(K, "fuse_object_records"), reason="native object geometry unavailable")


def compare(monkeypatch, function, *args, **kwargs):
    monkeypatch.setattr(native, "object_kernels", None)
    expected = function(*args, **kwargs)
    monkeypatch.setattr(native, "object_kernels", K)
    actual = function(*args, **kwargs)
    return expected, actual


@pytest.mark.parametrize("limit", [None, 0, 7, 10000])
@pytest.mark.parametrize("mad", [0., 2.5])
def test_strided_depth_lifting_preserves_mad_and_seeded_sample_order(monkeypatch, limit, mad):
    rng = np.random.default_rng(78)
    depth = rng.uniform(.1, 10., (49, 61))
    depth[::3, ::5] = 0.
    depth[::5, ::3] = np.nan
    depth[::7, ::4] = np.inf
    mask = rng.random(depth.shape) > .4
    intrinsics = np.array([[43.2, 0., 21.7], [0., 39.1, 14.3], [0., 0., 1.]])
    for crop, selected in ((depth[2:40:2, 3:48:3], mask[2:40:2, 3:48:3]),
                           (depth[::-2, ::-3], mask[::-2, ::-3]), (depth, None)):
        expected, actual = compare(monkeypatch, gu.back_project_depth, intrinsics, crop,
            mask=selected, max_points=limit,depth_mad_factor=mad,pixel_origin=(-3,17))
        np.testing.assert_array_equal(expected, actual)


@pytest.mark.parametrize("n", [1, 2, 3, 17, 1000])
@pytest.mark.parametrize("trim", [0., 2., 10., 33.3])
def test_object_trimmed_bounds_exact(monkeypatch, n, trim):
    points = np.random.default_rng(n).uniform(-13, 17, (n, 3))
    expected, actual = compare(monkeypatch, gu.bbox3d_from_points, points, trim)
    np.testing.assert_array_equal(expected, actual)


def test_object_voxel_selection_components_and_distinct_threshold(monkeypatch):
    rng = np.random.default_rng(15)
    points = np.vstack([rng.uniform(-1,-.7,(90,3)), rng.uniform(5.,5.3,(90,3)),
                        [[-4.,-4.,-4.],[-4.,-4.,-4.]], np.zeros((5,3))])
    points = points[rng.permutation(len(points))]
    expected,actual = compare(monkeypatch,voxel_downsample_indices,points,.1)
    np.testing.assert_array_equal(expected,actual)
    for minimum in (0, 1, len(expected), len(expected)+1):
        assert K.object_has_distinct_voxels(points,.1,minimum) == (len(expected) >= minimum)
    for size in (.1,.2):
        expected,actual = compare(monkeypatch,gu.dominant_spatial_component,points,size)
        np.testing.assert_array_equal(expected,actual)
    wide = points+np.array([2.e7, -2.e7, 1.e7])
    expected,actual = compare(monkeypatch,voxel_downsample_indices,wide,.1)
    np.testing.assert_array_equal(expected,actual)
    # Unsupported float32 arithmetic and extreme coordinates use reference.
    expected,actual = compare(monkeypatch,voxel_downsample_indices,points.astype(np.float32),.1)
    np.testing.assert_array_equal(expected,actual)


def test_support_radius_strict_boundary_and_tree():
    r = .25
    reference = np.zeros((1,3))
    query = np.array([[0.,0,0],[r,0,0],[np.nextafter(r,0.),0,0],[np.nextafter(r,np.inf),0,0]])
    expected = cKDTree(reference).query(query,distance_upper_bound=r)[0] <= r
    np.testing.assert_array_equal(K.object_radius_hits(reference,query,r),expected)
    rng = np.random.default_rng(62)
    reference,query = rng.normal(size=(1500,3)),rng.normal(size=(1700,3))
    for radius in (.02,.1,.5):
        expected = cKDTree(reference).query(query,distance_upper_bound=radius)[0] <= radius
        np.testing.assert_array_equal(K.object_radius_hits(reference,query,radius),expected)


@pytest.mark.parametrize("window",[0,1,3])
def test_classification_native_unknown_and_contradiction_window(monkeypatch,window):
    depth = np.array([[2.,0.,4.,1.],[np.nan,1.,4.,3.],[1.,2.,3.,0.]])
    points = np.array([[1.,0.,2.],[2.,0.,2.],[4.,0.,2.],[3.,1.,1.],[0.,2.,1.],
                     [2.,4.,2.],[-.5,0.,1.],[3.5,0.,1.],[0.,0.,-1.],[99.,0.,1.]])
    ref,actual = compare(monkeypatch,gc.project_and_classify,np.eye(3),np.eye(4),depth,points,.1,window)
    for a,b in zip(ref,actual):
        np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize("track_support",[False,True])
def test_native_fusion_cap_preserves_records_and_fixed_frame_bounds(monkeypatch,track_support):
    old = np.column_stack([np.arange(80)*.21,np.ones(80),np.ones(80)])
    incoming = np.vstack([old[::2]+[.001,0.,0.],
                         np.column_stack([np.arange(80,180)*.21,np.ones(100),np.ones(100)])])

    def run(kernels):
        monkeypatch.setattr(native,"object_kernels",kernels)
        m = ObjectMap(voxel_size=.1,max_points_per_object=50,bbox_min_support=2 if track_support else 1,
                    bbox_trim_percentile=2.,min_geometry_voxels=3)
        m.capture_id = 10
        obj = m.spawn(np.array([0.,0.,20.,20.]),old,"fence",.9,1.)
        obj.hits = 3
        obj.point_log_odds[::3] = 1.
        obj.point_membership[::4] = -.2
        if track_support:
            obj.point_support[::5] = 3.
        obj.point_capture[::2] = 9
        m.capture_id = 11
        m._fuse_points(obj,incoming)
        assert len(obj.points_world) == 50
        return obj,m.stats
    expected,a = run(None);actual,b = run(K)
    for name in ("points_world","point_capture","point_log_odds","point_membership","point_support","bbox3d"):
        np.testing.assert_array_equal(getattr(expected,name),getattr(actual,name),err_msg=name)
    assert expected.box_capture == actual.box_capture and a == b


def test_native_association_candidate_gates_keep_assignment_ties(monkeypatch):
    m = ObjectMap(voxel_size=.1,min_geometry_voxels=1)
    a = m.spawn(np.array([0.,0.,10.,10.]),np.array([[0.,0.,0.],[1.,1.,1.]]),"fence",.9,1.)
    b = m.spawn(np.array([1.,1.,10.,10.]),np.array([[.1,.1,.1],[.7,.7,.7]]),"fence",.9,1.)
    c = m.spawn(np.array([1.,1.,10.,10.]),np.array([[3.,3.,3.]]),"pole",.9,1.)
    boxes = [np.array([.1,.1,.1,.6,.6,.6]),np.array([0.,0.,0.,1.,1.,1.]),None]
    labels = ["fence","fence","pole"]
    ref,actual = compare(monkeypatch,association.associate_3d,boxes,labels,[a,b,c],
                       candidate_objects=[1,0,2],candidate_detections=[1,0,2])
    assert ref == actual
    for fn,dim in ((gu.iou_xyxy_matrix,2),(gu.iou_3d_matrix,3)):
        rng = np.random.default_rng(dim)
        low = rng.normal(size=(15,dim));high = low+rng.uniform(0,1,(15,dim))
        boxes = np.hstack([low,high])
        ref,native_result = compare(monkeypatch,fn,boxes,boxes[::-1])
        np.testing.assert_array_equal(ref,native_result)


@pytest.mark.parametrize("distribution", ["planar", "duplicate", "linear", "clustered"])
def test_support_tree_degenerate_and_sparse_queries(distribution):
    rng = np.random.default_rng(32)
    reference = rng.normal(size=(2301, 3))
    query = rng.normal(size=(3011, 3))
    if distribution == "planar":
        reference[:, 2] = 0.
    elif distribution == "duplicate":
        reference[:] = [1., 1., 1.]
    elif distribution == "linear":
        reference[:, 1:] = 0.
    else:
        reference[:2000] *= .01
        reference[2000:] += 20.
    query[:200] = reference[:200]
    for radius in (.001, .08, .3):
        expected = cKDTree(reference).query(query, distance_upper_bound=radius)[0] <= radius
        np.testing.assert_array_equal(K.object_radius_hits(reference, query, radius), expected)
