#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace supermap_kernels {

struct MaskBounds {
  std::size_t x_min = 0;
  std::size_t y_min = 0;
  std::size_t x_max = 0;
  std::size_t y_max = 0;
};

// Decode foreground spans [start, length] into a caller-owned boolean
// image. Spans may overlap or arrive unordered. Optional width computes a
// half-open 2D bounding box directly from the union of runs; width=0 skips
// bounds. The supplied spans and output must not alias. Throws before
// modifying the output if any run or the image layout is invalid.
MaskBounds decode_mask_runs(const std::int64_t* runs, std::size_t count,
                           std::size_t size, std::size_t width, bool* output);

// Canonical uint32 [start,length] pairs for the typed wire and CUDA formats.
// Consecutive foreground pixels are merged and the mask is never modified.
std::vector<std::uint32_t> encode_mask_spans(const bool* mask, std::size_t size);
std::vector<std::uint32_t> canonical_mask_spans(const std::int64_t* runs, std::size_t count,
                                               std::size_t size);

}  // namespace supermap_kernels
