#include "supermap_kernels/pinhole_projection.hpp"
#include "pinhole_math.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace supermap_kernels {

void validate_pinhole_camera(const PinholeCamera& camera) {
  if (!(camera.fx > 0 && camera.fy > 0) || !std::isfinite(camera.fx)
      || !std::isfinite(camera.fy) || !std::isfinite(camera.cx) || !std::isfinite(camera.cy)
      || camera.width <= 0 || camera.height <= 0) {
    throw std::invalid_argument("invalid pinhole calibration");
  }
  for (double x : camera.rotation) if (!std::isfinite(x)) throw std::invalid_argument("invalid camera rotation");
  for (double x : camera.translation) if (!std::isfinite(x)) throw std::invalid_argument("invalid camera translation");
  // Rigid pose, not a scaled/sheared camera basis.
  const auto* r = camera.rotation;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double dot = r[i]*r[j] + r[3+i]*r[3+j] + r[6+i]*r[6+j];
      if (std::abs(dot - (i==j ? 1. : 0.)) > (i==j ? 2e-5 : 1e-5)) throw std::invalid_argument("non-rigid camera rotation");
    }
  }
  const auto det = r[0]*(r[4]*r[8]-r[5]*r[7])-r[1]*(r[3]*r[8]-r[5]*r[6])+r[2]*(r[3]*r[7]-r[4]*r[6]);
  if (std::abs(det-1.) > 2e-5) throw std::invalid_argument("non-rigid camera rotation");
}

std::size_t validate_projection(const double* xyz, std::size_t points,
                                const PinholeCamera* cameras, std::size_t count,
                                const std::int32_t* u, const std::int32_t* v,
                                const double* depth) {
  const auto max = std::numeric_limits<std::size_t>::max();
  if (count > 32 || (count && points > max/count) || points > max/(3*sizeof(double))
      || (points && !xyz) || (count && !cameras)) {
    throw std::invalid_argument("invalid projection input size or buffer");
  }
  const auto total = points*count;
  if (total > max/sizeof(double) || (total && (!u || !v || !depth))) {
    throw std::invalid_argument("invalid projection output size or buffer");
  }
  for (std::size_t c = 0; c < count; ++c) validate_pinhole_camera(cameras[c]);
  return total;
}

void project_pinhole_cpu(const double* xyz, std::size_t points,
                         const PinholeCamera* cameras, std::size_t count,
                         std::int32_t* u, std::int32_t* v, double* depth) {
  validate_projection(xyz, points, cameras, count, u, v, depth);
  for (std::size_t c = 0; c < count; ++c) {
    for (std::size_t i = 0; i < points; ++i) {
      const auto k = c*points+i;
      detail::project_one(xyz+3*i, cameras[c], u[k], v[k], depth[k]);
    }
  }
}

}  // namespace supermap_kernels
