#pragma once

#include <cstddef>
#include <cstdint>

namespace supermap_kernels {

// Rectified calibration, with a continuous world-from-camera rigid pose.
// Row-major rotation; this small plain type can be copied to a device.
struct PinholeCamera {
  double rotation[9];
  double translation[3];
  double fx, fy, cx, cy;
  std::int32_t width, height;
};

// Arrays are camera-major C x N, preserving the original point order.
// A point outside/behind the camera or non-finite has u=v=-1 and depth=0.
// Pixel centres round to nearest-even (the reference NumPy policy).
// Input and output arrays must be contiguous, correctly sized and non-aliasing.
void project_pinhole_cpu(const double* xyz, std::size_t points,
                         const PinholeCamera* cameras, std::size_t count,
                         std::int32_t* u, std::int32_t* v, double* depth);

// Calibration preflight shared by projection and camera annotation.
void validate_pinhole_camera(const PinholeCamera& camera);

// Shared preflight used by CPU and CUDA before touching output buffers.
std::size_t validate_projection(const double* xyz, std::size_t points,
                                const PinholeCamera* cameras, std::size_t count,
                                const std::int32_t* u, const std::int32_t* v,
                                const double* depth);

}  // namespace supermap_kernels
