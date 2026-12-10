#pragma once

#include "supermap_kernels/camera_annotation.hpp"
#include <memory>

namespace supermap_kernels {

// Canonical start/length runs in detection order. Offsets address run pairs;
// empty offsets disable association for this camera (host fallback).
struct PackedCameraMasks {
  std::vector<std::uint32_t> runs, offsets;
};

struct AnnotationTiming {
  double wall_ms = 0, upload_ms = 0, kernel_ms = 0, count_readback_ms = 0,
         download_ms = 0, host_unpack_ms = 0;
  std::size_t upload_bytes = 0, download_bytes = 0, device_capacity_bytes = 0,
              projected_points = 0, mask_upload_bytes = 0, mask_download_bytes = 0,
              masks = 0;
};

// One upload per scan, stable camera-major compact output. Device projection,
// exact per-pixel reduction, footprint occlusion and compaction share buffers.
// This is synchronous at the host API; one workspace per calling worker.
class CudaAnnotationWorkspace {
 public:
  explicit CudaAnnotationWorkspace(int device = 0);
  ~CudaAnnotationWorkspace();
  CudaAnnotationWorkspace(const CudaAnnotationWorkspace&) = delete;
  CudaAnnotationWorkspace& operator=(const CudaAnnotationWorkspace&) = delete;
  std::vector<CameraProjection> project(const double* xyz, const std::int64_t* input_map,
                                      std::size_t points, const PinholeCamera* cameras,
                                      std::size_t count, double radius_m, std::int64_t max_px,
                                      double tolerance, double gap_m);
  std::vector<CameraProjection> project_with_masks(const double* xyz, const std::int64_t* input_map,
                                      std::size_t points, const PinholeCamera* cameras,
                                      std::size_t count, double radius_m, std::int64_t max_px,
                                      double tolerance, double gap_m, const PackedCameraMasks* masks);
  AnnotationTiming last_timing() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace supermap_kernels
