"""Compiled kernels for semantic_mapping (C++, pybind11).

Each function reimplements one NumPy/SciPy routine of semantic_mapping, which
stays the reference implementation and the fallback when this package is not
installed: dense-cloud surface normals, edges and components
(``semantic_mapping.dense_cloud``) and depth-buffer splatting
(``semantic_mapping.geometry_utils.splat_depth_buffer``). The kernels release
the GIL, and ``workers`` threads (-1: all cores) never change a result.
"""
from supermap_kernels._native import (  # noqa: F401
    API_VERSION,
    __version__,
    connected_components,
    depth_image,
    fill_sparse_depth,
    fit_ground_plane,
    occlusion_visible,
    remap_edges,
    splat_depth_buffer,
    surface_edges,
    surface_graph,
    surface_normals,
    within,
)

try:
    from supermap_kernels._native import (  # noqa: F401
        decode_corrections, explicit_transform, is_rigid_transform,
    )
except ImportError:
    pass

try:
    from supermap_kernels._native import transform_xyz  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import filter_depth  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import fuse_camera_evidence  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import transform_captures, rebin_corrected_voxels  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import project_scan_history  # noqa: F401
except ImportError:
    pass

# Additive API: bindings built before the mask decoder remain usable.
try:
    from supermap_kernels._native import decode_mask_spans  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import (  # noqa: F401
        CUDA_COMPILED,
        cuda_projection_available,
        project_pinhole_cpu,
    )
except ImportError:
    CUDA_COMPILED = False

if CUDA_COMPILED:
    from supermap_kernels._native import CudaProjectionWorkspace  # noqa: F401

try:
    from supermap_kernels._native import project_annotation_cpu, vote_camera_labels_cpu  # noqa: F401
except ImportError:
    pass

if CUDA_COMPILED:
    try:
        from supermap_kernels._native import CudaAnnotationWorkspace  # noqa: F401
    except ImportError:
        pass

try:
    from supermap_kernels._native import encode_mask_spans, canonical_mask_spans  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import reduce_voxel_evidence  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import prepare_voxel_scan, match_voxel_cells  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import SURFACE_GRID_REUSE  # noqa: F401
except ImportError:
    SURFACE_GRID_REUSE = False

if CUDA_COMPILED:
    try:
        from supermap_kernels._native import CudaSurfaceWorkspace  # noqa: F401
    except ImportError:
        pass

try:
    from supermap_kernels._native import (  # noqa: F401
        PersistentSurfaceSnapshot, update_persistent_surface, assign_stable_regions, remap_voxel_metadata,
    )
except ImportError:
    pass

try:
    from supermap_kernels._native import (  # noqa: F401
        PersistentMapState, advance_persistent_map, adopt_persistent_map,
    )
except ImportError:
    pass

try:
    from supermap_kernels._native import PERSISTENT_GEOMETRY_ACCELERATOR  # noqa: F401
except ImportError:
    PERSISTENT_GEOMETRY_ACCELERATOR = False
if CUDA_COMPILED:
    try:
        from supermap_kernels._native import CudaPersistentWorkspace  # noqa: F401
    except ImportError:
        pass

try:
    from supermap_kernels._native import summarize_regions  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import (  # noqa: F401
        collect_object_depth, lift_object_depth, object_voxel_indices, object_has_distinct_voxels,
        object_dominant_component, object_bounds, object_radius_hits, fuse_object_records,
        classify_object_projection, object_box_iou_matrix, object_3d_candidates,
    )
except ImportError:
    pass

try:
    from supermap_kernels._native import decode_object_cloud, CpuObjectDepthWorkspace  # noqa: F401
except ImportError:
    pass
if CUDA_COMPILED:
    try:
        from supermap_kernels._native import CudaObjectDepthWorkspace  # noqa: F401
    except ImportError:
        pass

try:
    from supermap_kernels._native import CALIBRATED_LIFT  # noqa: F401
except ImportError:
    CALIBRATED_LIFT = False

try:
    from supermap_kernels._native import assess_body, observe_label, count_evidence  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import camera_mask_evidence  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import reconcile_registered  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import dense_output  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import camera_view, reconcile_tracks, surviving_ids  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import project_box_views  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import image_association_cost  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import scene_relations  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import predict_track, update_track, track_gates  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import ObjectRecordState, object_3d_candidate_pairs  # noqa: F401
except ImportError:
    pass

try:
    from supermap_kernels._native import object_surface_normals, fit_gravity_object_box  # noqa: F401
    from supermap_kernels._native import gravity_obb_bounds  # noqa: F401
except ImportError:
    pass
