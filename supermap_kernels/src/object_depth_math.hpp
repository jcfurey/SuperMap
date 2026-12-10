#pragma once
#include "pinhole_math.hpp"
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SM_DEPTH_HD __host__ __device__
#else
#define SM_DEPTH_HD
#endif

namespace supermap_kernels::detail {

// Same divide then round-to-even as NumPy, with integer range checks
// before conversion. All input z values used by the caller are measured.
SM_DEPTH_HD inline std::int32_t object_depth_pixel(double hx,double hy,double z,int width,int height) {
  if(!(z>1e-6&&z<=1.7976931348623157e308))return -1;
  const double x=hx/z,y=hy/z;
  if(!(x>=-.5&&x<=static_cast<double>(width)-.5&&y>=-.5&&y<=static_cast<double>(height)-.5))return -1;
  const double u=even_round(x),v=even_round(y);
  if(!(u>=0&&u<width&&v>=0&&v<height))return -1;
  return static_cast<std::int32_t>(v)*width+static_cast<std::int32_t>(u);
}
SM_DEPTH_HD inline int object_footprint_radius(double scale,double z,int limit) {
  const double r=floor(scale/z+.5);
  return static_cast<int>(r<limit?r:static_cast<double>(limit));
}
} // namespace supermap_kernels::detail
#undef SM_DEPTH_HD
