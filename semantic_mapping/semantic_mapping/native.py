"""Optional compiled kernels: the ``supermap_kernels`` package (C++, pybind11).

The NumPy/SciPy implementations in this package are the reference and the
fallback. When ``supermap_kernels`` is installed (colcon builds it with the
workspace or offline with ``pip install ./supermap_kernels``), geometry,
projection, pose corrections, tracking and evidence reduction use its available
entry points. ``kernels`` is None when the
package is missing, was built for another kernel API, or the environment sets
``SUPERMAP_NATIVE_KERNELS=0`` (to compare against, or fall back to, the reference).
"""
from __future__ import annotations

import os
import threading
from functools import lru_cache

API_VERSION = 1
"""Kernel API this code calls; a build reporting another version is ignored."""

try:
    import supermap_kernels as _module
except ImportError:  # optional: everything falls back to NumPy/SciPy
    _module = None

kernels = None
if getattr(_module, "API_VERSION", None) == API_VERSION and os.environ.get("SUPERMAP_NATIVE_KERNELS", "1") != "0":
    kernels = _module

# Decoder and rigid-pose checks are additive, so an older installed wheel
# can still provide the remaining kernels.
pose_kernels = (kernels if os.environ.get("SUPERMAP_NATIVE_POSE", "1") != "0"
                and hasattr(kernels, "decode_corrections") else None)

native_transforms = os.environ.get("SUPERMAP_NATIVE_TRANSFORMS", "1") != "0"
native_output = os.environ.get("SUPERMAP_NATIVE_OUTPUT", "1") != "0"


@lru_cache(maxsize=1)
def _compatible_dot_mode(module):
    """Select a matching BLAS reduction for the three FP64 batch products.

    Rounding before flooring a voxel or rounding a pixel is observable.
    BLAS implementations may fuse products or reorder their accumulation.
    Check both kernel orders once and retain NumPy if neither matches.
    """
    from itertools import product

    import numpy as np

    rng = np.random.default_rng(7240)
    modes = [True, False]
    for n in (2, 3, 17, 64, 1025, 4096):
        p = rng.standard_normal((n, 3))
        t = rng.standard_normal((4, 4))
        if n == 64:
            p = np.array(list(product([0., -0., 1., -1.], repeat=3)))
            t = np.diag([-1., -1., 1., 1.])
            t[:3, 3] = -0.
        h = np.column_stack((p, np.ones(n)))
        world = p @ t[:3, :3].T + t[:3, 3]
        homogeneous = (t @ h.T).T[:, :3]
        k = t[:3, :3].copy()
        pixels = (k @ p.T).T
        projection = t.copy()
        projection[:3, 3] = 0.
        modes = [fused for fused in modes
                 if module.transform_xyz(p, t, fused, True).tobytes() == world.tobytes()
                 and module.transform_xyz(p, t, fused, False).tobytes() == homogeneous.tobytes()
                 and np.array_equal(module.transform_xyz(p, projection, fused, False), pixels)]
        if not modes:
            return None
    return modes[0]


def dot_mode():
    if native_transforms and hasattr(kernels, "transform_xyz"):
        return _compatible_dot_mode(kernels)
    return None

# Independently ablate the annotation migration while retaining native geometry.
annotation_kernels = kernels if os.environ.get("SUPERMAP_NATIVE_ANNOTATION", "1") != "0" else None
native_mask_evidence = os.environ.get("SUPERMAP_NATIVE_MASK_EVIDENCE", "1") != "0"

# CUDA is explicit. Workspaces are per calling thread, not per scan or a
# globally shared CUDA stream. CPU remains the operational default.
annotation_backend = os.environ.get("SUPERMAP_ANNOTATION_BACKEND", "cpu").lower()
if annotation_backend not in ("cpu", "cuda"):
    raise ValueError("SUPERMAP_ANNOTATION_BACKEND must be cpu or cuda")

_annotation_local = threading.local()


def _cuda_annotation_enabled():
    return (annotation_backend == "cuda" and os.environ.get("SUPERMAP_NATIVE_ANNOTATION", "1") != "0"
            and os.environ.get("SUPERMAP_NATIVE_KERNELS", "1") != "0")


def check_annotation_backend():
    """Check the requested accelerator without allocating a workspace on the configuring thread."""
    if _cuda_annotation_enabled() and (annotation_kernels is None or not hasattr(annotation_kernels, "CudaAnnotationWorkspace")
                                      or not annotation_kernels.cuda_projection_available()):
        raise RuntimeError("CUDA annotation requested but unavailable; select cpu or build SUPERMAP_ENABLE_CUDA=ON")


def cuda_annotation_workspace():
    """Return a lazily constructed per-worker workspace or None for CPU/reference."""
    if not _cuda_annotation_enabled():
        return None
    if not hasattr(_annotation_local, "workspace"):
        check_annotation_backend()
        _annotation_local.workspace = annotation_kernels.CudaAnnotationWorkspace()
    return _annotation_local.workspace

# Independent CUDA mask association ablation; initially opt-in.
cuda_mask_association = (annotation_backend == "cuda" and annotation_kernels is not None
                         and os.environ.get("SUPERMAP_CUDA_MASK_ASSOCIATION", "0") == "1")

# Native voxel indexing is independent of annotation and CUDA geometry.
voxel_kernels = kernels if os.environ.get("SUPERMAP_NATIVE_VOXEL", "1") != "0" else None

surface_grid_reuse = os.environ.get("SUPERMAP_SURFACE_GRID_REUSE", "1") != "0"

# Full-snapshot CUDA surface graph is independently selectable from the
# persistent CUDA workspace configured below.
surface_backend = os.environ.get("SUPERMAP_SURFACE_BACKEND", "cpu").lower()
if surface_backend not in ("cpu", "cuda"):
    raise ValueError("SUPERMAP_SURFACE_BACKEND must be cpu or cuda")
_surface_local = threading.local()


def cuda_surface_workspace():
    if surface_backend != "cuda" or os.environ.get("SUPERMAP_NATIVE_KERNELS", "1") == "0":
        return None
    if not hasattr(_surface_local,"workspace"):
        if kernels is None or not hasattr(kernels,"CudaSurfaceWorkspace") or not kernels.cuda_projection_available():
            raise RuntimeError("CUDA surface graph requested but unavailable; select cpu or build SUPERMAP_ENABLE_CUDA=ON")
        _surface_local.workspace = kernels.CudaSurfaceWorkspace()
    return _surface_local.workspace

# Independently ablate the native persistent graph/evidence transition.
persistent_kernels = kernels if os.environ.get("SUPERMAP_NATIVE_PERSISTENT", "1") != "0" else None

# Retained grid/component state and fused map transaction can be ablated
# independently from the N3.1 native graph and metadata primitives.
persistent_state = os.environ.get("SUPERMAP_NATIVE_PERSISTENT_STATE", "1") != "0"

# Persistent CUDA acceleration is independently opt-in. CPU retains exact
# topology/reconciliation and the portable reference path.
persistent_geometry = os.environ.get("SUPERMAP_PERSISTENT_GEOMETRY", "cpu").lower()
if persistent_geometry not in ("cpu", "cuda", "cuda-neighbors"):
    raise ValueError("SUPERMAP_PERSISTENT_GEOMETRY must be cpu, cuda or cuda-neighbors")
persistent_edge_runs = os.environ.get("SUPERMAP_PERSISTENT_EDGE_RUNS", "1") != "0"
_persistent_local = threading.local()


def new_cuda_persistent_workspace():
    if persistent_geometry == "cpu" or persistent_kernels is None:
        return None
    if (not hasattr(persistent_kernels, "CudaPersistentWorkspace")
            or not persistent_kernels.cuda_projection_available()):
        raise RuntimeError("CUDA persistent geometry requested but unavailable; select cpu or build SUPERMAP_ENABLE_CUDA=ON")
    return persistent_kernels.CudaPersistentWorkspace(gpu_halo=persistent_geometry == "cuda")


def cuda_persistent_workspace():
    """Thread-local helper for standalone graph calls (not map ownership)."""
    if persistent_geometry == "cpu" or persistent_kernels is None:
        return None
    if not hasattr(_persistent_local, "workspace"):
        _persistent_local.workspace = new_cuda_persistent_workspace()
    return _persistent_local.workspace


sparse_dense_evidence = os.environ.get("SUPERMAP_SPARSE_DENSE_EVIDENCE", "1") != "0"
native_region_summary = os.environ.get("SUPERMAP_NATIVE_REGION_SUMMARY", "1") != "0"

# N4.1 object geometry ablation, independent of dense graph and annotation.
object_kernels = kernels if os.environ.get("SUPERMAP_NATIVE_OBJECT", "1") != "0" else None

# Independent N4.2 ablation. CPU remains portable, CUDA must be explicitly
# requested; an unavailable CUDA backend is not silently substituted.
object_depth_backend = os.environ.get("SUPERMAP_OBJECT_DEPTH_BACKEND", "cpu").lower()
if object_depth_backend not in ("reference", "cpu", "cuda"):
    raise ValueError("SUPERMAP_OBJECT_DEPTH_BACKEND must be reference, cpu or cuda")
object_depth_kernels = kernels if object_depth_backend != "reference" else None
_object_depth_local = threading.local()


def new_object_depth_workspace():
    if object_depth_backend == "reference" or kernels is None:
        return None
    if object_depth_backend == "cuda":
        if (object_depth_kernels is None or not hasattr(object_depth_kernels, "CudaObjectDepthWorkspace")
                or not object_depth_kernels.cuda_projection_available()):
            raise RuntimeError("CUDA object depth requested but unavailable; select cpu or build SUPERMAP_ENABLE_CUDA=ON")
        return object_depth_kernels.CudaObjectDepthWorkspace()
    if object_depth_kernels is not None and hasattr(object_depth_kernels, "CpuObjectDepthWorkspace"):
        return object_depth_kernels.CpuObjectDepthWorkspace()
    return None


def object_depth_workspace():
    """Per-thread scratch for helpers outside the owned live node."""
    key = (object_depth_backend, object_depth_kernels, kernels)
    if getattr(_object_depth_local, "key", None) != key:
        _object_depth_local.workspace = new_object_depth_workspace()
        _object_depth_local.key = key
    return _object_depth_local.workspace

# Independent N4.3 ownership/evidence transition ablation. Keep N4.1
# numerical kernels independently selectable from persistent record state.
object_record_kernels = object_kernels if os.environ.get("SUPERMAP_NATIVE_OBJECT_STATE", "1") != "0" else None

tracking_kernels = (object_kernels if os.environ.get("SUPERMAP_NATIVE_TRACKING", "1") != "0"
                    and hasattr(object_kernels, "update_track") else None)

registry_kernels = (object_record_kernels if os.environ.get("SUPERMAP_NATIVE_REGISTRY", "1") != "0"
                    and hasattr(object_record_kernels, "camera_view") else None)

# O1/O2: optional, independent object normal/OBB numerical backend.
object_obb_kernels = kernels if os.environ.get("SUPERMAP_NATIVE_OBJECT_OBB", "1") != "0" else None
