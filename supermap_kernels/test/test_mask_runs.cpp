#include "supermap_kernels/mask_runs.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

using supermap_kernels::decode_mask_runs;

int main() {
  std::array<bool, 20> out{};
  // Unordered and overlapping spans, including a span crossing a row.
  const std::int64_t runs[] = {12, 3, 3, 4, 5, 3};
  auto bounds = decode_mask_runs(runs, 3, out.size(), 5, out.data());
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (out[i] != ((i >= 3 && i < 8) || (i >= 12 && i < 15))) return 1;
  }
  if (bounds.x_min != 0 || bounds.x_max != 5 || bounds.y_min != 0 || bounds.y_max != 3) return 2;
  // On validation failure, never alter an existing caller buffer.
  const auto before = out;
  const std::vector<std::uint32_t> canonical{3,5,12,3};
  if (supermap_kernels::encode_mask_spans(out.data(),out.size())!=canonical ||
      supermap_kernels::canonical_mask_spans(runs,3,out.size())!=canonical) return 7;
  const std::int64_t invalid[] = {0, 2, 1, std::numeric_limits<std::int64_t>::max()};
  try {
    decode_mask_runs(invalid, 2, out.size(), 5, out.data());
    return 3;
  } catch (const std::invalid_argument&) {}
  if (out != before) return 4;
  bounds = decode_mask_runs(nullptr, 0, out.size(), 5, out.data());
  if (bounds.x_max || bounds.y_max) return 5;
  for (bool b : out) if (b) return 6;
  decode_mask_runs(nullptr, 0, 0, 0, nullptr);
  return 0;
}
