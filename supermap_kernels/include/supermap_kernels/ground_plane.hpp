#pragma once

#include <array>
#include <cstddef>

namespace supermap_kernels {

enum class GroundStatus { Empty, OutOfRange, Level, Fitted };

struct GroundFit {
  GroundStatus status;
  std::array<double, 3> plane;  // z = ax + by + c
};

// Use the lowest return in each XY cell. If the ground samples lack
// two-dimensional support, return a level plane at the low anchor.
GroundFit fit_ground_plane(const double* xyz, std::size_t n, double tolerance_m,
                           double max_slope, double cell_m, int iterations);

}  // namespace supermap_kernels
