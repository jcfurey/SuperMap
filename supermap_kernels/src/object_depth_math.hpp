#pragma once
#include "pinhole_math.hpp"
#include "point_math.hpp"
#include "supermap_kernels/object_depth.hpp"
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SM_DEPTH_HD __host__ __device__
#else
#define SM_DEPTH_HD
#endif

namespace supermap_kernels::detail {

// A coarse cell covers multiple pixels even with zero cell radius. Keep
// the full-resolution z buffer when the requested pixel radius is zero.
inline int footprint_grid(int grid, int max_px) {
  return max_px == 0 ? 1 : grid;
}

inline int footprint_limit(int grid, int max_px, int width, int height) {
  const int cap = max_px / grid + (max_px % grid != 0);
  const int extent = width > height ? width : height;
  return cap < extent ? cap : extent;
}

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
template<DotMode mode>
SM_DEPTH_HD inline std::int32_t calibrated_pixel(const double* p,const DepthCalibration& k,
                                                int width,int height) {
  return object_depth_pixel(dot3<mode>(k.rows,p[0],p[1],p[2]),
                            dot3<mode>(k.rows+3,p[0],p[1],p[2]),p[2],width,height);
}

SM_DEPTH_HD inline int object_footprint_radius(double scale,double z,int limit) {
  const double r=floor(scale/z+.5);
  return static_cast<int>(r<limit?r:static_cast<double>(limit));
}
} // namespace supermap_kernels::detail
#undef SM_DEPTH_HD
