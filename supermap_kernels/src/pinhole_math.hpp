#pragma once

#include "supermap_kernels/pinhole_projection.hpp"
#include <cmath>

#if defined(__CUDACC__)
#define SUPERMAP_HD __host__ __device__
#else
#define SUPERMAP_HD
#endif

namespace supermap_kernels::detail {

// Match NumPy's ties-to-even pixel centres regardless of the host fenv.
// Only values already bounded to a finite image coordinate reach this.
SUPERMAP_HD inline double even_round(double value) {
  const double lo = floor(value);
  const double fraction = value - lo;
  if (fraction < .5) return lo;
  if (fraction > .5) return lo + 1.;
  return fmod(lo, 2.) == 0. ? lo : lo + 1.;
}

SUPERMAP_HD inline void project_one(const double* point, const PinholeCamera& camera,
                                    std::int32_t& u, std::int32_t& v, double& depth) {
  const double x = point[0] - camera.translation[0];
  const double y = point[1] - camera.translation[1];
  const double z = point[2] - camera.translation[2];
  const auto* r = camera.rotation;
  // Invert a rigid transform as (world_point - translation) @ R.
  const double cx = x*r[0] + y*r[3] + z*r[6];
  const double cy = x*r[1] + y*r[4] + z*r[7];
  const double cz = x*r[2] + y*r[5] + z*r[8];
  u = v = -1;
  depth = 0.;
  if (!(cz > 1e-6) || !(cz <= 1.7976931348623157e308)) return;
  const double px = camera.fx*cx/cz + camera.cx;
  const double py = camera.fy*cy/cz + camera.cy;
  // These comparisons also reject NaN, infinities and integer overflow.
  if (!(px >= -.5 && px <= static_cast<double>(camera.width)-.5 &&
        py >= -.5 && py <= static_cast<double>(camera.height)-.5)) return;
  const double rx = even_round(px), ry = even_round(py);
  if (!(rx >= 0 && rx < camera.width && ry >= 0 && ry < camera.height)) return;
  u = static_cast<std::int32_t>(rx);
  v = static_cast<std::int32_t>(ry);
  depth = cz;
}

}  // namespace supermap_kernels::detail

#undef SUPERMAP_HD
