#pragma once

#include "supermap_kernels/point_transform.hpp"
#include <cstdint>
#include <vector>

namespace supermap_kernels {

// Borrowed, immutable XYZ in the original sensor frame. Only a directly
// measured representative may carry evidence. All other returns can still
// become independent cells on a later trajectory.
struct HistoryScan {
  const double* xyz;
  std::size_t count;
  Transform4d pose, previous;
  std::int64_t capture;
  const std::int64_t* rows;
  const std::int32_t* labels;
  const float* confidence;
  const double* stamps;
  std::size_t measured;
};

struct HistoryLabel {
  double stamp;
  float confidence;
  std::int32_t label;
  std::uint32_t row;
};

// Tags below the high bit are scan ordinals. The remaining tags index
// directly measured evidence. The total ordering makes reduction independent
// of the CPU/GPU reduction tree.
constexpr std::uint32_t measured_bit = 1u << 31;
struct HistoryWinner {
  const std::uint32_t* tags;
  const HistoryLabel* labels;
  std::uint32_t rows;

#ifdef __CUDACC__
  __host__ __device__
#endif
  std::uint32_t operator()(std::uint32_t i, std::uint32_t j) const {
    // CUB also invokes the functor for inactive lanes in the last
    // partial tile. Those values do not necessarily name input rows.
    if (i>=rows) return j;
    if (j>=rows) return i;
    const auto a = tags[i], b = tags[j];
    if ((a & b & measured_bit) != 0) {
      const auto& first = labels[a ^ measured_bit];
      const auto& second = labels[b ^ measured_bit];
      if (first.confidence != second.confidence) return first.confidence > second.confidence ? i : j;
      if (first.stamp != second.stamp) return first.stamp > second.stamp ? i : j;
    } else if (a != b) {
      // A label wins over an unknown. Without evidence, reproduce scan
      // union's first return in the most recent contributing cloud.
      return a > b ? i : j;
    }
    return i < j ? i : j;
  }
};

struct HistoryProjection {
  std::vector<std::int64_t> cells, captures, prior, input;
  std::vector<double> xyz, stamps;
  std::vector<std::int32_t> labels;
  std::vector<float> confidence;
};

using HistorySelector = bool (*)(const std::vector<HistoryScan>&, const std::vector<HistoryLabel>&,
                                std::size_t, double, DotMode, std::size_t, std::vector<std::uint32_t>&);

// All allocations are staged. No partial projection is returned on failure.
// A selector can decline coordinates outside its packed range, in which
// case the entire generation is computed with full signed CPU indices.
HistoryProjection project_history(const std::vector<HistoryScan>& scans,
                                  const std::int64_t* old_cells, std::size_t old_count,
                                  double voxel_size, std::size_t capacity, DotMode mode,
                                  double now, double ttl, int workers, HistorySelector selector = nullptr);

bool cuda_select_history(const std::vector<HistoryScan>& scans, const std::vector<HistoryLabel>& labels,
                         std::size_t count, double size, DotMode mode, std::size_t capacity,
                         std::vector<std::uint32_t>& winners);

}  // namespace supermap_kernels
