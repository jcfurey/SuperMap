"""Normal-aligned observed envelopes, independent of authoritative AABB state."""
import math

import numpy as np
import pytest

from semantic_mapping import native
from semantic_mapping.object_map import ObjectMap
from semantic_mapping.oriented_boxes import (
    BoxStatus, ObbPolicy, OrientedBoxCache, fit_gravity_box, object_normals,
)
from semantic_mapping.types import ObjectStatus


def rotate(points, yaw, translation=(4.,-2.,.3)):
    c,s = math.cos(yaw),math.sin(yaw)
    return points@np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])+translation


def faces(yaw, both=True, origin=(4.,-2.,.3)):
    u,v = np.meshgrid(np.linspace(-1.,1.,21),np.linspace(0.,1.4,15))
    p = np.column_stack([u.ravel(),np.full(u.size,.5),v.ravel()])
    if both:
        u,v = np.meshgrid(np.linspace(-.5,.5,11),np.linspace(0.,1.4,15))
        p = np.vstack([p,np.column_stack([np.full(u.size,1.),u.ravel(),v.ravel()])])
    return rotate(p,yaw,origin)


def axis_error(a,b):
    return abs((a-b+math.pi/4) % (math.pi/2)-math.pi/4)


@pytest.fixture(params=["reference","native"])
def implementation(request, monkeypatch):
    if request.param == "native" and not hasattr(native.kernels,"object_surface_normals"):
        pytest.skip("native object normals unavailable")
    monkeypatch.setattr(native,"object_obb_kernels",native.kernels if request.param == "native" else None)
    return request.param


@pytest.mark.parametrize("yaw", [-1.2,-.79,-.43,.16,.61,1.3])
@pytest.mark.parametrize("both", [False,True])
def test_rotated_observed_faces(implementation,yaw,both):
    points = faces(yaw,both)
    normals,reliable,quality,counts = object_normals(points)
    assert np.count_nonzero(reliable) > len(points)*.7
    assert np.all(counts[reliable] >= 5)
    fit = fit_gravity_box(points,normals,reliable,quality,np.ones(len(points)),.1,0.)
    assert fit.valid and axis_error(fit.yaw,yaw) < math.radians(3.)
    assert fit.inlier_fraction > .8
    assert np.all(fit.dimensions > 0)
    # No invented complete car depth: with one measured plane, the
    # orthogonal extent is only the projected voxel padding.
    if not both:
        assert min(fit.dimensions[:2]) < .15
        expected = rotate(np.array([[0.,.5,.7]]),yaw)[0]
        np.testing.assert_allclose(fit.center,expected,atol=1e-10)
    c,s = math.cos(fit.yaw),math.sin(fit.yaw)
    basis = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    assert np.all(np.abs((points-fit.center)@basis) <= fit.dimensions/2.+1e-10)


def test_orientation_symmetry_signs_and_previous_axis(implementation):
    points = faces(.82,False)
    normals,reliable,quality,_ = object_normals(points)
    normals[::2] *= -1.
    a = fit_gravity_box(points,normals,reliable,quality,np.ones(len(points)),.1,2.)
    b = fit_gravity_box(points,-normals,reliable,quality,np.ones(len(points)),.1,2.,
                      previous_yaw=.82+math.pi)
    assert a.valid and b.valid and axis_error(a.yaw,b.yaw) < 1e-10
    assert abs((b.yaw-(.82+math.pi)+math.pi) % (2*math.pi)-math.pi) < 1e-10
    np.testing.assert_allclose(a.center,b.center,atol=1e-10)
    np.testing.assert_allclose(np.sort(a.dimensions),np.sort(b.dimensions),atol=1e-10)


def test_degenerate_horizontal_and_isotropic_directions(implementation):
    rng = np.random.default_rng(16)
    line = np.column_stack([np.linspace(-1,1,30),np.zeros(30),np.zeros(30)])
    n = object_normals(line)
    assert not n[1].any()
    fit = fit_gravity_box(line,*n[:3],np.ones(len(line)),.1,2.,previous_yaw=.6)
    assert fit.status == BoxStatus.INSUFFICIENT_NORMALS
    # Horizontal plane gives no yaw evidence.
    u,v = np.meshgrid(np.linspace(-1,1,21),np.linspace(-1,1,21))
    p = np.column_stack([u.ravel(),v.ravel(),np.zeros(u.size)])
    n = object_normals(p)
    assert n[1].any()
    assert fit_gravity_box(p,*n[:3],np.ones(len(p)),.1,2.).status == BoxStatus.INSUFFICIENT_NORMALS
    # Equally represented incompatible or cylindrical surface directions.
    a = np.linspace(0,2*math.pi,240,endpoint=False)
    normals = np.column_stack([np.cos(a),np.sin(a),np.zeros(len(a))])
    points = normals+np.column_stack([np.zeros(len(a)),np.zeros(len(a)),rng.uniform(0.,2.,len(a))])
    fit = fit_gravity_box(points,normals,np.ones(len(a),bool),np.ones(len(a)),np.ones(len(a)),.1,2.)
    assert fit.status == BoxStatus.AMBIGUOUS_DIRECTIONS
    assert not fit.valid


def test_robust_patch_vote_and_insufficient_patches(implementation):
    # Dense contamination in a single spatial patch must not outweigh
    # consistent wall evidence over geographically separated patches.
    rng = np.random.default_rng(21)
    wall = np.column_stack([np.linspace(0.,3.,60),np.zeros(60),np.tile([0.,.1,.2],20)])
    noise = rng.uniform(.01,.08,(200,3))
    points = np.vstack([wall,noise])
    good = np.tile([0.,1.,0.],(len(wall),1))
    bad = np.tile([1.,1.,0.],(len(noise),1))/np.sqrt(2.)
    normals = np.vstack([good,bad])
    policy = ObbPolicy(patch_size=.3)
    f = fit_gravity_box(points,normals,np.ones(len(points),bool),np.ones(len(points)),
                      np.ones(len(points)),.1,2.,policy)
    assert f.valid and axis_error(f.yaw,0.) < 1e-10
    assert f.patches >= 8
    f = fit_gravity_box(noise,bad,np.ones(len(noise),bool),np.ones(len(noise)),np.ones(len(noise)),.1,2.,policy)
    assert f.status == BoxStatus.INSUFFICIENT_PATCHES


def test_native_reference_normal_and_fit_parity(monkeypatch):
    if not hasattr(native.kernels,"object_surface_normals"):
        pytest.skip("native object normals unavailable")
    rng = np.random.default_rng(61)
    points = faces(.37,True)+rng.uniform(-.002,.002,faces(.37).shape)
    monkeypatch.setattr(native,"object_obb_kernels",None)
    ref = object_normals(points)
    a = fit_gravity_box(points,*ref[:3],np.ones(len(points)),.1,2.)
    monkeypatch.setattr(native,"object_obb_kernels",native.kernels)
    actual = object_normals(points)
    b = fit_gravity_box(points,*actual[:3],np.ones(len(points)),.1,2.)
    np.testing.assert_array_equal(actual[1],ref[1])
    np.testing.assert_array_equal(actual[3],ref[3])
    np.testing.assert_allclose(actual[2],ref[2],atol=1e-10)
    np.testing.assert_allclose(np.abs(np.sum(actual[0][ref[1]]*ref[0][ref[1]],axis=1)),1.,atol=1e-10)
    assert a.valid and b.valid and axis_error(a.yaw,b.yaw) < 1e-9
    np.testing.assert_allclose(a.center,b.center,atol=1e-9)
    np.testing.assert_allclose(a.dimensions,b.dimensions,atol=1e-9)


def test_cache_read_only_support_weight_and_correction(monkeypatch):
    m = ObjectMap(voxel_size=.1,bbox_min_support=2,min_geometry_voxels=3,min_geometry_hits=2)
    m.capture_id = 10
    obj = m.spawn(np.array([0.,0.,50.,50.]),faces(.35),"car",.9,1.)
    obj.status = ObjectStatus.ACTIVE
    obj.hits = obj.geometry_hits = 3
    obj.point_support[:] = 2.
    bbox = obj.bbox3d.copy()
    points = obj.points_world.copy()
    cache = OrientedBoxCache()
    a = cache.evaluate(m,[obj])[obj.instance_id]
    assert a.valid and cache.last_metrics["normal_recomputed"] == 1
    b = cache.evaluate(m,[obj])[obj.instance_id]
    assert b.valid and cache.last_metrics["cache_hits"] == 1
    obj.point_support[0] = 3.
    cache.evaluate(m,[obj])
    assert cache.last_metrics["normal_recomputed"] == 0 and cache.last_metrics["fit_recomputed"] == 1
    np.testing.assert_array_equal(points,obj.points_world)
    np.testing.assert_array_equal(bbox,obj.bbox3d)
    # A captured, in-place coordinate change is detected even with the
    # same native ndarray/record owner. World center moves by the delta.
    obj.points_world[:] += [2.,3.,1.]
    c = cache.evaluate(m,[obj])[obj.instance_id]
    assert c.valid and cache.last_metrics["normal_recomputed"] == 1
    np.testing.assert_allclose(c.center,b.center+[2.,3.,1.],atol=.015)
    assert axis_error(c.yaw,b.yaw) < .015
    obj.status = ObjectStatus.DISAPPEARED
    assert cache.evaluate(m,[obj]) == {} and len(cache.entries) == 0


def test_invalid_inputs(implementation):
    with pytest.raises(ValueError):
        object_normals(np.array([[1.,np.nan,3.]]))
    p = np.zeros((3,3))
    with pytest.raises(ValueError):
        fit_gravity_box(p,p,np.ones(2,bool),np.ones(3),np.ones(3),.1,2.)
    with pytest.raises(ValueError):
        ObbPolicy(min_neighbors=33)


def test_world_frame_heading_and_graph_correction_are_distinct():
    from scipy.spatial.transform import Rotation
    from semantic_mapping.geometry_utils import invert_se3, transform_points
    from semantic_mapping.pipeline import PipelineConfig, SemanticMappingPipeline

    points = faces(.31, False)
    # Robot rotation and translation do not define the box axes. Reconstruct
    # the same world face from genuinely different body frames.
    prior = math.nan
    for angles in ((0.,0.,0.),(.2,-.1,.9),(-.1,.3,-1.4)):
        T = np.eye(4);T[:3,:3] = Rotation.from_euler("xyz",angles).as_matrix()
        T[:3,3] = [1.,2.,.7]
        measured = transform_points(invert_se3(T),points)
        restored = transform_points(T,measured)
        ns = object_normals(restored)
        f = fit_gravity_box(restored,*ns[:3],np.ones(len(restored)),.1,0.,previous_yaw=prior)
        assert f.valid and axis_error(f.yaw,.31) < 1e-9
        prior = f.yaw
    pipe = SemanticMappingPipeline(PipelineConfig(voxel_size=.1,min_geometry_voxels=3,min_geometry_hits=2))
    m = pipe.object_map;m.capture_id = 10
    obj = m.spawn(np.array([0.,0.,30.,30.]), points,"fence",.9,1.)
    obj.hits = obj.geometry_hits = 3;obj.status = ObjectStatus.ACTIVE
    cache = OrientedBoxCache()
    before = cache.evaluate(m,[obj])[obj.instance_id]
    assert before.valid
    delta = np.eye(4);delta[:3,:3] = Rotation.from_euler("z",.47).as_matrix();delta[:3,3] = [2.,-1.,.2]
    assert pipe.apply_pose_corrections({10:delta})
    after = cache.evaluate(m,[obj])[obj.instance_id]
    assert after.valid and cache.last_metrics["normal_recomputed"] == 1
    assert axis_error(after.yaw,before.yaw+.47) < 1e-8
    # Trimmed face bounds need not transform exactly due to direction-specific
    # voxel padding, but the center of the same local envelope does.
    np.testing.assert_allclose(after.center,transform_points(delta,before.center[None])[0],atol=1e-8)
