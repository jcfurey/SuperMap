#include "supermap_kernels/object_depth.hpp"
#include "object_depth_math.hpp"
#include "cuda_workspace.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <mutex>

namespace supermap_kernels {
using namespace cuda_detail;
namespace {
using Bits=unsigned long long;
constexpr Bits infinity_bits=0x7ff0000000000000ULL;
using Clock=std::chrono::steady_clock;
double ms(Clock::duration t){return std::chrono::duration<double,std::milli>(t).count();}
double elapsed(cudaEvent_t a,cudaEvent_t b){float t=0;check(cudaEventElapsedTime(&t,a,b),"measure object depth phase");return t;}
unsigned blocks(std::size_t n){return static_cast<unsigned>(std::min<std::size_t>((n-1)/256+1,65535));}
__device__ Bits bits(double d){return static_cast<Bits>(__double_as_longlong(d));}
__device__ double value(Bits d){return __longlong_as_double(static_cast<long long>(d));}
__global__ void clear_depth(Bits* image,std::size_t n){
  for(std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;
      i+=static_cast<std::size_t>(blockDim.x)*gridDim.x)image[i]=infinity_bits;
}
__global__ void project_depth(const double* hx,const double* hy,const double* z,std::size_t n,
                              int w,int h,std::int32_t* pixels,Bits* nearest){
  for(std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;
      i+=static_cast<std::size_t>(blockDim.x)*gridDim.x){
    const auto p=detail::object_depth_pixel(hx[i],hy[i],z[i],w,h);pixels[i]=p;
    if(nearest&&p>=0)atomicMin(nearest+p,bits(z[i]));
  }
}
template<DotMode mode>
__global__ void project_calibrated(const double* xyz,DepthCalibration k,double* z,std::size_t n,
                                   int w,int h,std::int32_t* pixels,Bits* nearest) {
  for(std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;
      i+=static_cast<std::size_t>(blockDim.x)*gridDim.x){
    const double* point=xyz+3*i;
    const auto p=detail::calibrated_pixel<mode>(point,k,w,h);
    pixels[i]=p;
    z[i]=point[2];
    if(nearest&&p>=0)atomicMin(nearest+p,bits(point[2]));
  }
}
__global__ void splat_depth(const std::int32_t* pixels,const double* z,std::size_t n,int w,
                            int grid,int gw,int gh,double scale,int limit,Bits* footprint){
  for(std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;
      i+=static_cast<std::size_t>(blockDim.x)*gridDim.x){
    if(pixels[i]<0)continue;
    const int x=(pixels[i]%w)/grid,y=(pixels[i]/w)/grid;
    const int r=detail::object_footprint_radius(scale,z[i],limit);
    const auto x0=max(static_cast<long long>(x)-r,0LL),x1=min(static_cast<long long>(x)+r,static_cast<long long>(gw-1));
    const auto y0=max(static_cast<long long>(y)-r,0LL),y1=min(static_cast<long long>(y)+r,static_cast<long long>(gh-1));
    for(auto yy=y0;yy<=y1;++yy)for(auto xx=x0;xx<=x1;++xx)atomicMin(footprint+yy*gw+xx,bits(z[i]));
  }
}
__device__ bool support_neighbor(const Bits* nearest,int w,int h,int x,int y,double z,double gap){
  if(x<0||x>=w||y<0||y>=h)return false;
  return fabs(value(nearest[static_cast<std::size_t>(y)*w+x])-z)<=gap;
}
__global__ void filter_depth(std::int32_t* pixels,const double* z,std::size_t n,int w,int h,
                             int grid,int gw,double gap,const Bits* nearest,const Bits* footprint){
  for(std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;
      i+=static_cast<std::size_t>(blockDim.x)*gridDim.x){
    const auto p=pixels[i];if(p<0)continue;
    const int u=p%w,v=p/w;const double d=z[i];
    const bool dense=(support_neighbor(nearest,w,h,u-1,v,d,gap)||support_neighbor(nearest,w,h,u+1,v,d,gap))&&
      (support_neighbor(nearest,w,h,u,v-1,d,gap)||support_neighbor(nearest,w,h,u,v+1,d,gap));
    if(!dense&&d>value(footprint[static_cast<std::size_t>(v/grid)*gw+u/grid])+gap)pixels[i]=-2;
  }
}
}
struct CudaObjectDepthWorkspace::Impl {
  explicit Impl(int chosen):device(chosen){
    DeviceGuard guard(device);
    try {
      check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create object depth stream");
      for(auto& e:events)check(cudaEventCreate(&e),"create object depth timing event");
    }catch(...){for(auto e:events)if(e)cudaEventDestroy(e);if(stream)cudaStreamDestroy(stream);throw;}
  }
  ~Impl(){
    int prior;if(cudaGetDevice(&prior)!=cudaSuccess||cudaSetDevice(device)!=cudaSuccess)return;
    if(stream)cudaStreamSynchronize(stream);
    hx.release();hy.release();z.release();pixels.release();nearest.release();footprint.release();host_pixels.release();
    for(auto e:events)if(e)cudaEventDestroy(e);
    if(stream)cudaStreamDestroy(stream);cudaSetDevice(prior);
  }
  void capacity(ObjectDepthTiming& t) const{
    t.device_capacity_bytes=(hx.capacity+hy.capacity+z.capacity)*sizeof(double)+pixels.capacity*sizeof(std::int32_t)+
      (nearest.capacity+footprint.capacity)*sizeof(Bits);
    t.pinned_capacity_bytes=host_pixels.capacity*sizeof(std::int32_t);
  }
  int device;cudaStream_t stream=nullptr;cudaEvent_t events[6]={};
  DeviceBuffer<double> hx,hy,z;DeviceBuffer<std::int32_t> pixels;DeviceBuffer<Bits> nearest,footprint;
  PinnedBuffer<std::int32_t> host_pixels;mutable std::mutex mutex;ObjectDepthTiming timing;
};
CudaObjectDepthWorkspace::CudaObjectDepthWorkspace(int device){
  int count=0;check(cudaGetDeviceCount(&count),"enumerate CUDA object depth devices");
  if(device<0||device>=count)throw std::invalid_argument("CUDA object depth device unavailable");
  impl_=std::make_unique<Impl>(device);
}
CudaObjectDepthWorkspace::~CudaObjectDepthWorkspace()=default;
void CudaObjectDepthWorkspace::rasterize_impl(const Input& in,std::size_t n,
                                              const ObjectDepthOptions& o,double* depth){
  const auto start=Clock::now();
  std::lock_guard<std::mutex> guard(impl_->mutex);auto& p=*impl_;p.timing={};
  if(!n){p.capacity(p.timing);return;}
  DeviceGuard device(p.device);
  const auto w=o.width,h=o.height,grid=detail::footprint_grid(o.grid_px,o.max_px);
  const auto gw=static_cast<int>((static_cast<std::int64_t>(w)+grid-1)/grid);
  const auto gh=static_cast<int>((static_cast<std::int64_t>(h)+grid-1)/grid);
  const auto image_size=static_cast<std::size_t>(w)*h,footprint_size=static_cast<std::size_t>(gw)*gh;
  // Reuse the hx allocation for interleaved XYZ. The calibrated kernel
  // writes a compact Z buffer for the existing footprint and filter passes.
  p.hx.ensure(in.calibration?3*n:n);
  if(!in.calibration)p.hy.ensure(n);
  p.z.ensure(n);p.pixels.ensure(n);p.host_pixels.ensure(n);
  if(o.radius_m>0){p.nearest.ensure(image_size);p.footprint.ensure(footprint_size);}
  try {
    const auto record=[&](int i){check(cudaEventRecord(p.events[i],p.stream),"record object depth phase");};
    const auto upload=[&](double* dst,const double* src){check(cudaMemcpyAsync(dst,src,n*sizeof(double),cudaMemcpyHostToDevice,p.stream),"upload object depth projection");};
    record(0);
    if(in.calibration){
      check(cudaMemcpyAsync(p.hx.data,in.xyz,3*n*sizeof(double),cudaMemcpyHostToDevice,p.stream),
            "upload camera points");
    } else {
      upload(p.hx.data,in.hx);upload(p.hy.data,in.hy);upload(p.z.data,in.z);
    }
    record(1);
    if(o.radius_m>0){
      clear_depth<<<blocks(image_size),256,0,p.stream>>>(p.nearest.data,image_size);
      clear_depth<<<blocks(footprint_size),256,0,p.stream>>>(p.footprint.data,footprint_size);
    }
    auto* nearest=o.radius_m>0?p.nearest.data:nullptr;
    if(!in.calibration){
      project_depth<<<blocks(n),256,0,p.stream>>>(p.hx.data,p.hy.data,p.z.data,n,w,h,p.pixels.data,nearest);
    } else if(in.calibration->mode==DotMode::Fused){
      project_calibrated<DotMode::Fused><<<blocks(n),256,0,p.stream>>>(
          p.hx.data,*in.calibration,p.z.data,n,w,h,p.pixels.data,nearest);
    } else {
      project_calibrated<DotMode::Separate><<<blocks(n),256,0,p.stream>>>(
          p.hx.data,*in.calibration,p.z.data,n,w,h,p.pixels.data,nearest);
    }
    check(cudaGetLastError(),"launch object depth projection");record(2);
    if(o.radius_m>0){
      const int limit=detail::footprint_limit(grid,o.max_px,gw,gh);
      splat_depth<<<blocks(n),256,0,p.stream>>>(p.pixels.data,p.z.data,n,w,grid,gw,gh,(o.focal/grid)*o.radius_m,limit,p.footprint.data);
      check(cudaGetLastError(),"launch object depth footprint");
      record(3);
      filter_depth<<<blocks(n),256,0,p.stream>>>(p.pixels.data,p.z.data,n,w,h,grid,gw,o.gap_m,p.nearest.data,p.footprint.data);
      check(cudaGetLastError(),"launch object depth visibility");
    } else record(3);
    record(4);
    check(cudaMemcpyAsync(p.host_pixels.data,p.pixels.data,n*sizeof(std::int32_t),cudaMemcpyDeviceToHost,p.stream),"download object depth indices");record(5);
    check(cudaStreamSynchronize(p.stream),"wait for object depth");
    const auto scatter=Clock::now();
    for(std::size_t i=0;i<n;++i){
      const auto index=p.host_pixels.data[i];p.timing.projected+=index!=-1;
      if(index<0)continue;
      const double z=in.depth(i);
      auto& d=depth[index];if(d==0.||z<d)d=z;
      ++p.timing.surviving;
    }
    p.timing.scatter_ms=ms(Clock::now()-scatter);
    p.timing.upload_ms=elapsed(p.events[0],p.events[1]);p.timing.project_ms=elapsed(p.events[1],p.events[2]);
    p.timing.footprint_ms=elapsed(p.events[2],p.events[3]);p.timing.filter_ms=elapsed(p.events[3],p.events[4]);
    p.timing.kernel_ms=elapsed(p.events[1],p.events[4]);p.timing.download_ms=elapsed(p.events[4],p.events[5]);
    p.timing.upload_bytes=3*n*sizeof(double);p.timing.download_bytes=n*sizeof(std::int32_t);p.capacity(p.timing);
    p.timing.wall_ms=ms(Clock::now()-start);
  }catch(...){cudaStreamSynchronize(p.stream);throw;}
}
ObjectDepthTiming CudaObjectDepthWorkspace::last_timing()const{
  std::lock_guard<std::mutex> lock(impl_->mutex);return impl_->timing;
}
}  // namespace supermap_kernels
