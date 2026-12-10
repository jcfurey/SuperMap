"""Optional compiled kernels: the ``supermap_kernels`` package (C++, pybind11).

The NumPy/SciPy implementations in this package are the reference and the
fallback. When ``supermap_kernels`` is installed (colcon builds it with the
workspace; offline, ``pip install ./supermap_kernels``), the dense-cloud surface
graph and depth splatting run through it instead. ``kernels`` is None when the
package is missing, was built for another kernel API, or the environment sets
``SUPERMAP_NATIVE_KERNELS=0`` (to compare against, or fall back to, the reference).
"""
from __future__ import annotations

import os
import threading

API_VERSION = 1
"""Kernel API this code calls; a build reporting another version is ignored."""

try:
    import supermap_kernels as _module
except ImportError:  # optional: everything falls back to NumPy/SciPy
    _module = None

kernels = None
if getattr(_module, "API_VERSION", None) == API_VERSION and os.environ.get("SUPERMAP_NATIVE_KERNELS", "1") != "0":
    kernels = _module

# Independently ablate the annotation migration while retaining native geometry.
annotation_kernels = kernels if os.environ.get("SUPERMAP_NATIVE_ANNOTATION", "1") != "0" else None

# CUDA is explicit. Workspaces are per calling thread, not per scan or a
# globally shared CUDA stream. CPU remains the operational default.
annotation_backend = os.environ.get("SUPERMAP_ANNOTATION_BACKEND", "cpu").lower()
if annotation_backend not in ("cpu", "cuda"):
    raise ValueError("SUPERMAP_ANNOTATION_BACKEND must be cpu or cuda")

_annotation_local = threading.local()


def cuda_annotation_workspace():
    """Return a lazily constructed per-worker workspace or None for CPU/reference."""
    if (annotation_backend != "cuda" or os.environ.get("SUPERMAP_NATIVE_ANNOTATION", "1") == "0"
            or os.environ.get("SUPERMAP_NATIVE_KERNELS", "1") == "0"):
        return None
    if not hasattr(_annotation_local, "workspace"):
        if (annotation_kernels is None or not hasattr(annotation_kernels, "CudaAnnotationWorkspace")
                or not annotation_kernels.cuda_projection_available()):
            raise RuntimeError("CUDA annotation requested but unavailable; select cpu or build SUPERMAP_ENABLE_CUDA=ON")
        _annotation_local.workspace = annotation_kernels.CudaAnnotationWorkspace()
    return _annotation_local.workspace

# Independent CUDA mask association ablation; initially opt-in.
cuda_mask_association = (annotation_backend == "cuda" and annotation_kernels is not None
                         and os.environ.get("SUPERMAP_CUDA_MASK_ASSOCIATION", "0") == "1")

# Native voxel indexing is independent of annotation and CUDA geometry.
voxel_kernels = kernels if os.environ.get("SUPERMAP_NATIVE_VOXEL", "1") != "0" else None

surface_grid_reuse = os.environ.get("SUPERMAP_SURFACE_GRID_REUSE", "1") != "0"

# Full snapshot CUDA surface graph is explicit; partial/persistent graph
# updates retain the CPU path until their own device ownership is implemented.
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
