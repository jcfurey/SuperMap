#include "supermap_kernels/object_depth.hpp"
#include "object_depth_math.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace supermap_kernels {
namespace {
using Clock=std::chrono::steady_clock;
double ms(Clock::duration t){return std::chrono::duration<double,std::milli>(t).count();}
std::size_t field_bytes(int code) {
  switch(code){case 1:case 2:return 1;case 3:case 4:return 2;case 5:case 6:case 7:return 4;case 8:return 8;}
  throw std::invalid_argument("unsupported scalar PointCloud2 datatype");
}
template<class T>double read_value(const std::uint8_t* p,bool swap) {
  T v;
  if(swap){std::uint8_t bytes[sizeof(T)];std::reverse_copy(p,p+sizeof(T),bytes);std::memcpy(&v,bytes,sizeof(T));}
  else std::memcpy(&v,p,sizeof(T));
  return static_cast<double>(v);
}
double read_field(const std::uint8_t* p,int type,bool swap) {
  switch(type) {
    case 1:return read_value<std::int8_t>(p,false);case 2:return read_value<std::uint8_t>(p,false);
    case 3:return read_value<std::int16_t>(p,swap);case 4:return read_value<std::uint16_t>(p,swap);
    case 5:return read_value<std::int32_t>(p,swap);case 6:return read_value<std::uint32_t>(p,swap);
    case 7:return read_value<float>(p,swap);case 8:return read_value<double>(p,swap);
  }
  throw std::invalid_argument("unsupported scalar PointCloud2 datatype");
}
}
std::vector<double> decode_object_cloud(const std::uint8_t* data,std::size_t bytes,
                                        const CloudLayout& l,bool homogeneous) {
  const auto max=std::numeric_limits<std::size_t>::max();
  if(!l.width||!l.height)return {};
  if(!data||!l.point_step||l.width>max/l.point_step||l.row_step<l.width*l.point_step||
     !l.row_step||l.height>bytes/l.row_step||l.height>max/l.width)
    throw std::invalid_argument("PointCloud2 point_step/row_step/data too small for dimensions");
  for(const auto& field:l.xyz) {
    const auto size=field_bytes(field.datatype);
    if(field.offset>l.point_step||size>l.point_step-field.offset)
      throw std::invalid_argument("PointCloud2 xyz field extends beyond point_step");
  }
  const auto stride=homogeneous?4u:3u;
  if(l.height*l.width>max/(stride*sizeof(double)))throw std::invalid_argument("PointCloud2 xyz size overflow");
  const std::uint16_t one=1;const bool little=*reinterpret_cast<const std::uint8_t*>(&one)==1;
  const bool swap=l.big_endian==little;
  std::vector<double> out;out.reserve(l.height*l.width*stride);
  for(std::size_t row=0;row<l.height;++row) {
    auto* p=data+row*l.row_step;
    for(std::size_t col=0;col<l.width;++col,p+=l.point_step) {
      const double x=read_field(p+l.xyz[0].offset,l.xyz[0].datatype,swap);
      const double y=read_field(p+l.xyz[1].offset,l.xyz[1].datatype,swap);
      const double z=read_field(p+l.xyz[2].offset,l.xyz[2].datatype,swap);
      if(!(std::isfinite(x)&&std::isfinite(y)&&std::isfinite(z)))continue;
      out.push_back(x);out.push_back(y);out.push_back(z);
      if(homogeneous)out.push_back(1.);
    }
  }
  return out;
}
namespace {
template<class T>
void filter_range(const T* input, std::size_t n, double low, double high, T* output) {
  if ((n && (!input || !output)) || !std::isfinite(low) || !std::isfinite(high) ||
      low < 0. || high < 0. || (high > 0. && high < low)) {
    throw std::invalid_argument("invalid depth range");
  }
  const T limit = std::numeric_limits<T>::max();
  const T lower = low > limit ? std::numeric_limits<T>::infinity() : static_cast<T>(low);
  const T upper = high == 0. || high > limit ? limit : static_cast<T>(high);
  for (std::size_t i = 0; i < n; ++i) {
    const T z = input[i];
    // Ordered comparisons against finite bounds also exclude NaN and
    // infinities. Evaluate all lanes so this loop can be vectorized.
    output[i] = ((z > 0) & (z >= lower) & (z <= upper)) ? z : T{0};
  }
}
}  // namespace

void filter_depth(const double* input, std::size_t n, double low, double high, double* output) {
  filter_range(input, n, low, high, output);
}
void filter_depth(const float* input, std::size_t n, double low, double high, float* output) {
  filter_range(input, n, low, high, output);
}

void validate_object_depth(const double* hx,const double* hy,const double* z,std::size_t n,
                           const ObjectDepthOptions& o,const double* depth) {
  const auto pixels=static_cast<std::int64_t>(o.width)*o.height;
  if(o.width<=0||o.height<=0||pixels>std::numeric_limits<std::int32_t>::max()||
     (n&&(!hx||!hy||!z))||!depth||o.max_px<0||o.grid_px<1||
     !std::isfinite(o.focal)||o.focal<=0||!std::isfinite(o.radius_m)||o.radius_m<0||
     !std::isfinite(o.gap_m)||o.gap_m<0)
    throw std::invalid_argument("invalid object depth raster input/options");
}
void ObjectDepthRasterizer::rasterize(const double* hx,const double* hy,const double* z,std::size_t n,
                                       const ObjectDepthOptions& o,double* depth) {
  validate_object_depth(hx,hy,z,n,o,depth);
  rasterize_impl({hx,hy,z,nullptr,nullptr},n,o,depth);
}

void ObjectDepthRasterizer::rasterize_points(const double* xyz,std::size_t n,const DepthCalibration& k,
                                              const ObjectDepthOptions& o,double* depth) {
  validate_object_depth(xyz,xyz,xyz,n,o,depth);
  if(n>std::numeric_limits<std::size_t>::max()/(3*sizeof(double)))
    throw std::invalid_argument("object depth point count overflow");
  for(double v:k.rows)if(!std::isfinite(v))throw std::invalid_argument("nonfinite depth calibration");
  rasterize_impl({nullptr,nullptr,nullptr,xyz,&k},n,o,depth);
}

struct CpuObjectDepthWorkspace::Impl {
  std::vector<std::int32_t> pixels,touched;
  std::vector<double> nearest,footprint;
  mutable std::mutex mutex;
  ObjectDepthTiming timing;
};
CpuObjectDepthWorkspace::CpuObjectDepthWorkspace():impl_(std::make_unique<Impl>()){}
CpuObjectDepthWorkspace::~CpuObjectDepthWorkspace()=default;
void CpuObjectDepthWorkspace::rasterize_impl(const Input& in,std::size_t n,
                                             const ObjectDepthOptions& o,double* depth) {
  const auto start=Clock::now();
  std::lock_guard<std::mutex> lock(impl_->mutex);auto& p=*impl_;p.timing={};
  const auto w=o.width,h=o.height,grid=detail::footprint_grid(o.grid_px,o.max_px);
  const auto pixel_count=static_cast<std::size_t>(w)*h;
  if(o.radius_m>0){
    // Reserve before touching nearest so allocation failure cannot leave
    // an unrecorded nonzero pixel in the retained scratch image.
    p.touched.reserve(std::min(n,pixel_count));
    if(p.nearest.size()!=pixel_count){p.nearest.assign(pixel_count,0.);p.touched.clear();}
    else {for(auto i:p.touched)p.nearest[i]=0.;p.touched.clear();}
  }
  p.pixels.resize(n);
  auto phase=Clock::now();
  for(std::size_t i=0;i<n;++i) {
    if(in.calibration) {
      p.pixels[i]=in.calibration->mode==DotMode::Fused
          ? detail::calibrated_pixel<DotMode::Fused>(in.xyz+3*i,*in.calibration,w,h)
          : detail::calibrated_pixel<DotMode::Separate>(in.xyz+3*i,*in.calibration,w,h);
    } else p.pixels[i]=detail::object_depth_pixel(in.hx[i],in.hy[i],in.z[i],w,h);
    p.timing.projected+=p.pixels[i]>=0;
  }
  p.timing.project_ms=ms(Clock::now()-phase);
  phase=Clock::now();
  if(o.radius_m>0) {
    for(std::size_t i=0;i<n;++i)if(p.pixels[i]>=0) {
      auto index=p.pixels[i];auto& d=p.nearest[index];
      if(d==0.){d=in.depth(i);p.touched.push_back(index);}
      else d=std::min(d,in.depth(i));
    }
  }
  p.timing.nearest_ms=ms(Clock::now()-phase);phase=Clock::now();
  const auto gw=static_cast<int>((static_cast<std::int64_t>(w)+grid-1)/grid);
  const auto gh=static_cast<int>((static_cast<std::int64_t>(h)+grid-1)/grid);
  if(o.radius_m>0){
    p.footprint.assign(static_cast<std::size_t>(gw)*gh,0.);
    const int limit=detail::footprint_limit(grid,o.max_px,gw,gh);
    const double scale=(o.focal/grid)*o.radius_m;
    for(std::size_t i=0;i<n;++i)if(p.pixels[i]>=0) {
      const int x=(p.pixels[i]%w)/grid,y=(p.pixels[i]/w)/grid;
      const double z=in.depth(i);
      const auto r=detail::object_footprint_radius(scale,z,limit);
      const auto x0=std::max<std::int64_t>(static_cast<std::int64_t>(x)-r,0),x1=std::min<std::int64_t>(static_cast<std::int64_t>(x)+r,gw-1);
      const auto y0=std::max<std::int64_t>(static_cast<std::int64_t>(y)-r,0),y1=std::min<std::int64_t>(static_cast<std::int64_t>(y)+r,gh-1);
      for(auto yy=y0;yy<=y1;++yy)for(auto xx=x0;xx<=x1;++xx){
        auto& d=p.footprint[yy*gw+xx];if(d==0.||z<d)d=z;
      }
    }
  }
  p.timing.footprint_ms=ms(Clock::now()-phase);phase=Clock::now();
  for(std::size_t i=0;i<n;++i)if(p.pixels[i]>=0) {
    const int index=p.pixels[i],u=index%w,v=index/w;
    const double z=in.depth(i);
    if(o.radius_m>0){
      const auto found=[&](int x,int y){if(x<0||x>=w||y<0||y>=h)return false;
        const double d=p.nearest[static_cast<std::size_t>(y)*w+x];return d>0&&std::abs(d-z)<=o.gap_m;};
      const bool dense=(found(u-1,v)||found(u+1,v))&&(found(u,v-1)||found(u,v+1));
      const double near=p.footprint[static_cast<std::size_t>(v/grid)*gw+u/grid];
      if(!dense&&z>near+o.gap_m)continue;
    }
    auto& d=depth[index];if(d==0.||z<d)d=z;
    ++p.timing.surviving;
  }
  p.timing.filter_ms=ms(Clock::now()-phase);
  p.timing.scratch_bytes=(p.pixels.capacity()+p.touched.capacity())*sizeof(std::int32_t)+
    (p.nearest.capacity()+p.footprint.capacity())*sizeof(double);
  p.timing.wall_ms=ms(Clock::now()-start);
}
ObjectDepthTiming CpuObjectDepthWorkspace::last_timing()const{
  std::lock_guard<std::mutex> lock(impl_->mutex);return impl_->timing;
}
}  // namespace supermap_kernels
