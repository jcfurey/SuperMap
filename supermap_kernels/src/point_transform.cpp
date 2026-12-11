#include "supermap_kernels/point_transform.hpp"
#include "point_math.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace supermap_kernels {
namespace {

template<DotMode mode, bool preserve_invalid>
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
inline std::size_t apply(const double* p, std::size_t n, const double* t, double* out) {
  std::size_t valid = 0;
  for (std::size_t i = 0; i < n; ++i, p += 3, out += 3) {
    const double x = p[0], y = p[1], z = p[2];
    if constexpr (preserve_invalid) {
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        out[0] = x; out[1] = y; out[2] = z;
        continue;
      }
    }
    ++valid;
    out[0] = detail::dot3<mode>(t, x, y, z) + t[3];
    out[1] = detail::dot3<mode>(t+4, x, y, z) + t[7];
    out[2] = detail::dot3<mode>(t+8, x, y, z) + t[11];
  }
  return valid;
}

// Keep the binary portable across x86 machines. Only this implementation
// requires the FMA instruction. The generic version uses standard libm.
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("fma")))
std::size_t apply_fma(const double* p, std::size_t n, const double* t, bool preserve, double* out) {
  return preserve ? apply<DotMode::Fused, true>(p, n, t, out)
                  : apply<DotMode::Fused, false>(p, n, t, out);
}
#endif

}  // namespace

std::size_t transform_xyz(const double* points, std::size_t n, const Transform4d& t,
                          DotMode mode, bool preserve, double* out) {
  if ((n && (!points || !out)) || n > std::numeric_limits<std::size_t>::max()/(3*sizeof(double))) {
    throw std::invalid_argument("invalid point transform buffers");
  }
  if (mode == DotMode::Fused) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (__builtin_cpu_supports("fma")) return apply_fma(points, n, t.data(), preserve, out);
#endif
    return preserve ? apply<DotMode::Fused, true>(points, n, t.data(), out)
                    : apply<DotMode::Fused, false>(points, n, t.data(), out);
  }
  return preserve ? apply<DotMode::Separate, true>(points, n, t.data(), out)
                  : apply<DotMode::Separate, false>(points, n, t.data(), out);
}

std::vector<double> transform_captures(const double* points, const std::int64_t* ids, std::size_t n,
                                       const CaptureDeltas& changes, DotMode mode,
                                       std::vector<std::int64_t>* singletons) {
  if ((n && (!points || !ids)) || n > std::numeric_limits<std::size_t>::max()/(3*sizeof(double))) {
    throw std::invalid_argument("invalid capture buffers");
  }
  std::unordered_map<std::int64_t, std::vector<std::size_t>> groups;
  for (std::size_t i = 0; i < n; ++i) {
    if (changes.count(ids[i])) groups[ids[i]].push_back(i);
  }
  if (groups.empty()) return {};
  std::vector<double> result(points, points + 3*n);
  std::vector<double> scratch;
  for (const auto& group : groups) {
    const auto& rows = group.second;
    const auto& delta = changes.at(group.first);
    if (singletons && rows.size() == 1) {
      singletons->push_back(static_cast<std::int64_t>(rows.front()));
    } else if (rows.back() - rows.front() + 1 == rows.size()) {
      const auto start = 3*rows.front();
      transform_xyz(points + start, rows.size(), delta, mode, false, result.data() + start);
    } else {
      scratch.resize(3*rows.size());
      for (std::size_t i = 0; i < rows.size(); ++i) {
        std::copy_n(points + 3*rows[i], 3, scratch.data() + 3*i);
      }
      transform_xyz(scratch.data(), rows.size(), delta, mode, false, scratch.data());
      for (std::size_t i = 0; i < rows.size(); ++i) {
        std::copy_n(scratch.data() + 3*i, 3, result.data() + 3*rows[i]);
      }
    }
  }
  return result;
}

}  // namespace supermap_kernels
