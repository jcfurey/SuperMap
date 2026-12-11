#pragma once

#include "supermap_kernels/pose_graph.hpp"
#include <cstddef>
#include <unordered_map>
#include <vector>

namespace supermap_kernels {

// Select the reduction order explicitly. A fused operation rounds the
// product and running sum just once, as in a BLAS FMA microkernel.
enum class DotMode { Separate, Fused };

// Apply the first three rows of a row-major homogeneous transform to an
// interleaved XYZ cloud. In preserve_invalid mode keep invalid rows intact
// and return the count of finite input rows. Otherwise return n.
std::size_t transform_xyz(const double* points, std::size_t n, const Transform4d& transform,
                          DotMode mode, bool preserve_invalid, double* output);

using CaptureDeltas = std::unordered_map<std::int64_t, Transform4d>;

// Empty result means no affected points. The optional singletons list
// defers one-row groups to a caller with a distinct GEMV reduction.
std::vector<double> transform_captures(const double* points, const std::int64_t* ids, std::size_t n,
                                       const CaptureDeltas& changes, DotMode mode,
                                       std::vector<std::int64_t>* singletons = nullptr);

}  // namespace supermap_kernels
