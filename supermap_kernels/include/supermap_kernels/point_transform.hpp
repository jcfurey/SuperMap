#pragma once

#include "supermap_kernels/pose_graph.hpp"
#include <cstddef>

namespace supermap_kernels {

// Select the reduction order explicitly. A fused operation rounds the
// product and running sum just once, as in a BLAS FMA microkernel.
enum class DotMode { Separate, Fused };

// Apply the first three rows of a row-major homogeneous transform to an
// interleaved XYZ cloud. In preserve_invalid mode keep invalid rows intact
// and return the count of finite input rows. Otherwise return n.
std::size_t transform_xyz(const double* points, std::size_t n, const Transform4d& transform,
                          DotMode mode, bool preserve_invalid, double* output);

}  // namespace supermap_kernels
