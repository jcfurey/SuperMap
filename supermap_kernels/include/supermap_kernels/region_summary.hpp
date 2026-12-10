#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace supermap_kernels {
struct RegionSummary {
  std::vector<std::int32_t> ids;
  std::vector<std::int64_t> counts,label_pairs,label_counts,label_offsets;
  std::vector<double> low,high;
};
// Ascending region IDs and label IDs, preserving original point order for
// extrema. Negative region IDs are excluded, unknown labels are counted.
RegionSummary summarize_regions(const double* points,const std::int32_t* regions,
                                const std::int32_t* labels,std::size_t n);
}  // namespace supermap_kernels
