#pragma once

#include "supermap_kernels/pinhole_projection.hpp"
#include <memory>

namespace supermap_kernels {

struct ProjectionTiming {
  float upload_ms = 0, kernel_ms = 0, download_ms = 0;
};

// Only defined by the optional CUDA library. Buffers grow and are reused;
// one explicit workspace per application/worker, no global device state.
// The call completes all transfers before returning to its caller.
bool cuda_projection_available() noexcept;
class CudaProjectionWorkspace {
 public:
  explicit CudaProjectionWorkspace(int device = 0);
  ~CudaProjectionWorkspace();
  CudaProjectionWorkspace(const CudaProjectionWorkspace&) = delete;
  CudaProjectionWorkspace& operator=(const CudaProjectionWorkspace&) = delete;
  void project(const double* xyz, std::size_t points, const PinholeCamera* cameras,
               std::size_t count, std::int32_t* u, std::int32_t* v, double* depth);
  ProjectionTiming last_timing() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace supermap_kernels
