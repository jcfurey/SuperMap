#include "supermap_kernels/mask_runs.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace supermap_kernels {

MaskBounds decode_mask_runs(const std::int64_t* runs, std::size_t count,
                           std::size_t size, std::size_t width, bool* output) {
  if ((size && output == nullptr) || (count && runs == nullptr) ||
      (width && size % width != 0) ||
      count > std::numeric_limits<std::size_t>::max() / 2) {
    throw std::invalid_argument("invalid mask buffer or image layout");
  }
  bool ordered = true;
  std::size_t previous = 0;
  // Validate all signed runs before any output mutation. Subtract rather
  // than adding untrusted start/length, which may overflow a signed sum.
  for (std::size_t i = 0; i < count; ++i) {
    const auto start = runs[2 * i], length = runs[2 * i + 1];
    if (start < 0 || length <= 0 ||
        static_cast<std::uint64_t>(start) > size ||
        static_cast<std::uint64_t>(length) > size - static_cast<std::size_t>(start)) {
      throw std::invalid_argument("mask_runs must contain valid integer [start, positive length] spans");
    }
    const auto begin = static_cast<std::size_t>(start);
    if (i && begin < previous) ordered = false;
    previous = begin;
  }

  using Span = std::pair<std::size_t, std::size_t>;
  const auto span_at = [&](std::size_t i) -> Span {
    const auto begin = static_cast<std::size_t>(runs[2 * i]);
    return {begin, begin + static_cast<std::size_t>(runs[2 * i + 1])};
  };
  std::vector<Span> sorted;
  if (!ordered) {
    sorted.reserve(count);
    for (std::size_t i = 0; i < count; ++i) sorted.push_back(span_at(i));
    std::sort(sorted.begin(), sorted.end());
  }
  if (size) std::fill_n(output, size, false);
  MaskBounds bounds;
  bool have_bounds = false;
  const auto write = [&](Span s) {
    std::fill(output + s.first, output + s.second, true);
    if (!width) return;
    const auto first_row = s.first / width;
    const auto last_row = (s.second - 1) / width;
    // A run crossing a row boundary contains both edge columns.
    const auto x_min = first_row == last_row ? s.first % width : 0;
    const auto x_max = first_row == last_row ? (s.second - 1) % width + 1 : width;
    if (!have_bounds) {
      bounds = {x_min, first_row, x_max, last_row + 1};
      have_bounds = true;
    } else {
      bounds.x_min = std::min(bounds.x_min, x_min);
      bounds.y_min = std::min(bounds.y_min, first_row);
      bounds.x_max = std::max(bounds.x_max, x_max);
      bounds.y_max = std::max(bounds.y_max, last_row + 1);
    }
  };
  // Union runs before filling: even pathological overlapping spans write
  // at most O(size) foreground pixels, not the sum of overlapping lengths.
  if (count) {
    Span current = ordered ? span_at(0) : sorted[0];
    for (std::size_t i = 1; i < count; ++i) {
      Span next = ordered ? span_at(i) : sorted[i];
      if (next.first <= current.second) {
        current.second = std::max(current.second, next.second);
      } else {
        write(current);
        current = next;
      }
    }
    write(current);
  }
  return bounds;
}

std::vector<std::uint32_t> encode_mask_spans(const bool* mask, std::size_t size) {
  if (size > std::numeric_limits<std::uint32_t>::max() || (size && !mask))
    throw std::invalid_argument("mask exceeds packed uint32 image capacity");
  std::vector<std::uint32_t> result;
  std::size_t i=0;
  if constexpr (sizeof(bool)==1) {
    // Skip long homogeneous stretches eight bytes at a time. memcpy permits
    // unaligned masks/crops and avoids aliasing or out-of-bound word loads.
    // NumPy booleans treat every nonzero byte as true (including bool views).
    const auto* bytes=reinterpret_cast<const unsigned char*>(mask);
    constexpr std::uint64_t ones=0x0101010101010101ull, highs=0x8080808080808080ull;
    const auto word=[&](std::size_t at){std::uint64_t w;std::memcpy(&w,bytes+at,sizeof(w));return w;};
    while (i<size) {
      while (size-i>=8 && word(i)==0) i+=8;
      while (i<size && bytes[i]==0) ++i;
      if (i==size) break;
      const auto start=i;
      while (size-i>=8) {
        const auto w=word(i);
        if ((w-ones)&~w&highs) break;  // at least one zero byte
        i+=8;
      }
      while (i<size && bytes[i]!=0) ++i;
      result.push_back(static_cast<std::uint32_t>(start));
      result.push_back(static_cast<std::uint32_t>(i-start));
    }
  } else {
    while (i<size) {
      while (i<size && !mask[i]) ++i;
      if (i==size) break;
      const auto start=i;
      while (i<size && mask[i]) ++i;
      result.push_back(static_cast<std::uint32_t>(start));
      result.push_back(static_cast<std::uint32_t>(i-start));
    }
  }
  return result;
}

std::vector<std::uint32_t> canonical_mask_spans(const std::int64_t* runs, std::size_t count,
                                               std::size_t size) {
  if (size > std::numeric_limits<std::uint32_t>::max() || (count && !runs) ||
      count > std::numeric_limits<std::size_t>::max()/2)
    throw std::invalid_argument("invalid packed mask capacity");
  using Span=std::pair<std::uint32_t,std::uint32_t>;
  std::vector<Span> spans;
  spans.reserve(count);
  bool ordered=true;
  for (std::size_t i=0;i<count;++i) {
    const auto start=runs[2*i], length=runs[2*i+1];
    if (start<0 || length<=0 || static_cast<std::uint64_t>(start)>size ||
        static_cast<std::uint64_t>(length)>size-static_cast<std::size_t>(start))
      throw std::invalid_argument("invalid packed mask span");
    const auto begin=static_cast<std::uint32_t>(start), end=begin+static_cast<std::uint32_t>(length);
    if (!spans.empty() && begin<spans.back().first) ordered=false;
    spans.emplace_back(begin,end);
  }
  if (!ordered) std::sort(spans.begin(),spans.end());
  std::vector<std::uint32_t> result;
  for (const auto& span:spans) {
    if (!result.empty()) {
      const auto begin=result[result.size()-2], end=begin+result.back();
      if (span.first<=end) {result.back()=std::max(end,span.second)-begin;continue;}
    }
    result.push_back(span.first); result.push_back(span.second-span.first);
  }
  return result;
}

}  // namespace supermap_kernels
