#include "supermap_kernels/cuda_annotation.hpp"
#include "cuda_workspace.hpp"
#include "pinhole_math.hpp"

#include <cub/device/device_select.cuh>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>

namespace supermap_kernels {
using namespace cuda_detail;
namespace {

// IEEE positive finite FP64 depths have the same ordering as unsigned bits.
// All valid samples have z > 1e-6. The all-ones initial image is an unsigned
// sentinel greater than every such depth; only written pixels are read.
using DepthBits = unsigned long long;
struct Sample {
  double depth, nearest;
  std::int32_t index, v, u;
  std::uint8_t visible;
};

__device__ std::size_t pixel(const Sample& sample, int width) {
  return static_cast<std::size_t>(sample.v)*width+sample.u;
}
__device__ void lower(DepthBits* address, double depth) {
  atomicMin(address, static_cast<DepthBits>(__double_as_longlong(depth)));
}
__device__ double read_depth(const DepthBits* address) {
  return __longlong_as_double(static_cast<long long>(*address));
}

__global__ void project_scatter(const double* xyz, const std::int64_t* input_map, std::size_t n,
                                PinholeCamera camera, Sample* samples, std::uint8_t* valid, DepthBits* image) {
  for (std::size_t i = blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;
       i < n; i += static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    Sample sample{};
    sample.index = static_cast<std::int32_t>(i);
    sample.u = sample.v = -1;
    if (input_map[i] >= 0) detail::project_one(xyz+3*i, camera,sample.u,sample.v,sample.depth);
    valid[i] = sample.u >= 0;
    if (valid[i]) lower(image+pixel(sample,camera.width),sample.depth);
    samples[i] = sample;
  }
}

// Separate launch is essential: every nearest value must be captured before
// any footprint can lower the common image.
__global__ void gather_nearest(Sample* samples, const std::uint8_t* valid, std::size_t n,
                               const DepthBits* image, int width, double tolerance) {
  for (std::size_t i = blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;
       i < n; i += static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    if (!valid[i]) continue;
    auto& sample=samples[i];
    sample.nearest = read_depth(image+pixel(sample,width));
    sample.visible = sample.depth <= sample.nearest+tolerance;
  }
}

__global__ void splat(const Sample* samples, const std::uint8_t* valid, std::size_t n, DepthBits* image,
                      int width, int height, double scale, std::int64_t limit) {
  for (std::size_t i = blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;
       i < n; i += static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    if (!valid[i]) continue;
    const auto sample=samples[i];
    const auto radius=static_cast<std::int64_t>(fmin(floor(scale/sample.depth+.5),static_cast<double>(limit)));
    if (!radius) continue;
    const auto xlo=static_cast<std::int64_t>(sample.u)-radius, xhi=static_cast<std::int64_t>(sample.u)+radius;
    const auto ylo=static_cast<std::int64_t>(sample.v)-radius, yhi=static_cast<std::int64_t>(sample.v)+radius;
    const auto x0=xlo>0 ? xlo : 0, x1=xhi<width ? xhi : static_cast<std::int64_t>(width)-1;
    const auto y0=ylo>0 ? ylo : 0, y1=yhi<height ? yhi : static_cast<std::int64_t>(height)-1;
    for (auto y=y0; y<=y1; ++y) {
      auto* row=image+static_cast<std::size_t>(y)*width;
      for (auto x=x0; x<=x1; ++x) lower(row+x,sample.depth);
    }
  }
}

__global__ void apply_footprint(Sample* samples, const std::uint8_t* valid, std::size_t n,
                                const DepthBits* image, int width, double gap) {
  for (std::size_t i = blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;
       i < n; i += static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    if (!valid[i]) continue;
    auto& sample=samples[i];
    sample.visible &= sample.depth <= read_depth(image+pixel(sample,width))+gap;
  }
}

std::size_t image_pixels(const PinholeCamera& camera) {
  return static_cast<std::size_t>(camera.width)*static_cast<std::size_t>(camera.height);
}

double millis(std::chrono::steady_clock::duration duration) {
  return std::chrono::duration<double,std::milli>(duration).count();
}

double elapsed(cudaEvent_t from, cudaEvent_t to) {
  float ms=0;
  check(cudaEventElapsedTime(&ms,from,to),"measure annotation CUDA phase");
  return ms;
}

}  // namespace

struct CudaAnnotationWorkspace::Impl {
  explicit Impl(int chosen) : device(chosen) {
    DeviceGuard guard(device);
    try {
      check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create annotation stream");
      for (auto& event : events) check(cudaEventCreate(&event),"create annotation timing event");
    } catch (...) {
      for (auto event : events) if (event) cudaEventDestroy(event);
      if (stream) cudaStreamDestroy(stream);
      throw;
    }
  }
  ~Impl() {
    int previous;
    if (cudaGetDevice(&previous)!=cudaSuccess || cudaSetDevice(device)!=cudaSuccess) return;
    if (stream) cudaStreamSynchronize(stream);
    xyz.release(); map.release(); samples.release(); valid.release(); image.release();
    compact.release(); counts.release(); scratch.release(); host_counts.release(); host_samples.release();
    for (auto event : events) if (event) cudaEventDestroy(event);
    if (stream) cudaStreamDestroy(stream);
    cudaSetDevice(previous);
  }
  std::size_t device_bytes() const {
    return xyz.capacity*sizeof(double)+map.capacity*sizeof(std::int64_t)+
      (samples.capacity+compact.capacity)*sizeof(Sample)+valid.capacity+image.capacity*sizeof(DepthBits)+
      counts.capacity*sizeof(int)+scratch.capacity;
  }
  int device;
  cudaStream_t stream=nullptr;
  cudaEvent_t events[6]={};
  DeviceBuffer<double> xyz;
  DeviceBuffer<std::int64_t> map;
  DeviceBuffer<Sample> samples,compact;
  DeviceBuffer<std::uint8_t> valid,scratch;
  DeviceBuffer<DepthBits> image;
  DeviceBuffer<int> counts;
  PinnedBuffer<int> host_counts;
  PinnedBuffer<Sample> host_samples;
  mutable std::mutex mutex;
  AnnotationTiming timing;
};

CudaAnnotationWorkspace::CudaAnnotationWorkspace(int device) {
  int count=0;
  check(cudaGetDeviceCount(&count),"enumerate CUDA devices");
  if (device<0 || device>=count) throw std::invalid_argument("CUDA annotation device unavailable");
  impl_=std::make_unique<Impl>(device);
}
CudaAnnotationWorkspace::~CudaAnnotationWorkspace()=default;

std::vector<CameraProjection> CudaAnnotationWorkspace::project(
    const double* xyz, const std::int64_t* input_map, std::size_t points, const PinholeCamera* cameras,
    std::size_t count, double radius_m, std::int64_t max_px, double tolerance, double gap_m) {
  const auto started=std::chrono::steady_clock::now();
  const auto max=std::numeric_limits<std::size_t>::max();
  if (count>32 || points>static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      (count && points>max/count/sizeof(Sample)) || points>max/(3*sizeof(double)) ||
      (points && (!xyz || !input_map)) || (count && !cameras) ||
      !std::isfinite(radius_m) || radius_m<0 || max_px<0 || !std::isfinite(tolerance) || tolerance<0 ||
      !std::isfinite(gap_m) || gap_m<0) throw std::invalid_argument("invalid CUDA annotation inputs");
  std::size_t largest_image=0;
  for (std::size_t c=0;c<count;++c) {
    validate_pinhole_camera(cameras[c]);
    const auto pixels=static_cast<std::uint64_t>(cameras[c].width)*static_cast<std::uint64_t>(cameras[c].height);
    if (pixels>max/sizeof(DepthBits)) throw std::invalid_argument("CUDA annotation image size overflow");
    largest_image=std::max(largest_image,static_cast<std::size_t>(pixels));
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  auto& p=*impl_;
  p.timing={};
  std::vector<CameraProjection> result(count);
  if (!count || !points) { p.timing.device_capacity_bytes=p.device_bytes(); return result; }
  DeviceGuard guard(p.device);
  p.xyz.ensure(3*points); p.map.ensure(points); p.samples.ensure(points); p.valid.ensure(points);
  p.compact.ensure(points*count); p.image.ensure(largest_image); p.counts.ensure(count); p.host_counts.ensure(count);
  std::size_t scratch_bytes=0;
  check(cub::DeviceSelect::Flagged(nullptr,scratch_bytes,p.samples.data,p.valid.data,p.compact.data,p.counts.data,
                                   static_cast<int>(points),p.stream),"size stable compaction scratch");
  p.scratch.ensure(std::max<std::size_t>(1,scratch_bytes));
  const auto blocks=static_cast<unsigned>(std::min<std::size_t>((points-1)/256+1,65535));
  try {
    check(cudaEventRecord(p.events[0],p.stream),"record upload start");
    check(cudaMemcpyAsync(p.xyz.data,xyz,3*points*sizeof(double),cudaMemcpyHostToDevice,p.stream),"upload scan points");
    check(cudaMemcpyAsync(p.map.data,input_map,points*sizeof(std::int64_t),cudaMemcpyHostToDevice,p.stream),"upload valid map indices");
    check(cudaEventRecord(p.events[1],p.stream),"record annotation start");
    for (std::size_t c=0;c<count;++c) {
      const auto camera=cameras[c];
      check(cudaMemsetAsync(p.image.data,0xff,image_pixels(camera)*sizeof(DepthBits),p.stream),"clear shared depth image");
      project_scatter<<<blocks,256,0,p.stream>>>(p.xyz.data,p.map.data,points,camera,p.samples.data,p.valid.data,p.image.data);
      check(cudaGetLastError(),"launch indexed projection and scatter");
      gather_nearest<<<blocks,256,0,p.stream>>>(p.samples.data,p.valid.data,points,p.image.data,camera.width,tolerance);
      check(cudaGetLastError(),"launch pre-footprint depth gather");
      if (radius_m>0 && max_px>0) {
        const auto limit=std::min(max_px,static_cast<std::int64_t>(std::max(camera.width,camera.height)));
        splat<<<blocks,256,0,p.stream>>>(p.samples.data,p.valid.data,points,p.image.data,camera.width,camera.height,
                                        std::max(camera.fx,camera.fy)*radius_m,limit);
        check(cudaGetLastError(),"launch footprint depth reduction");
        apply_footprint<<<blocks,256,0,p.stream>>>(p.samples.data,p.valid.data,points,p.image.data,camera.width,std::max(tolerance,gap_m));
        check(cudaGetLastError(),"launch footprint visibility");
      }
      // CUB's flagged selection preserves source order, unlike an atomic append.
      check(cub::DeviceSelect::Flagged(p.scratch.data,scratch_bytes,p.samples.data,p.valid.data,p.compact.data+c*points,
                                       p.counts.data+c,static_cast<int>(points),p.stream),"compact projection");
    }
    check(cudaEventRecord(p.events[2],p.stream),"record compaction end");
    check(cudaMemcpyAsync(p.host_counts.data,p.counts.data,count*sizeof(int),cudaMemcpyDeviceToHost,p.stream),"read compact counts");
    check(cudaEventRecord(p.events[3],p.stream),"record count readback");
    check(cudaStreamSynchronize(p.stream),"wait for compact counts");
    std::size_t total=0;
    for (std::size_t c=0;c<count;++c) {
      const auto n=p.host_counts.data[c];
      if (n<0 || static_cast<std::size_t>(n)>points) throw std::runtime_error("invalid CUDA compact count");
      total+=static_cast<std::size_t>(n);
    }
    p.host_samples.ensure(total);
    check(cudaEventRecord(p.events[4],p.stream),"record compact download start");
    std::size_t offset=0;
    for (std::size_t c=0;c<count;++c) {
      const auto n=static_cast<std::size_t>(p.host_counts.data[c]);
      if (n) check(cudaMemcpyAsync(p.host_samples.data+offset,p.compact.data+c*points,n*sizeof(Sample),
                                   cudaMemcpyDeviceToHost,p.stream),"download valid projected samples");
      offset+=n;
    }
    check(cudaEventRecord(p.events[5],p.stream),"record compact download end");
    check(cudaStreamSynchronize(p.stream),"wait for compact projections");
    const auto unpack_start=std::chrono::steady_clock::now();
    offset=0;
    for (std::size_t c=0;c<count;++c) {
      const auto n=static_cast<std::size_t>(p.host_counts.data[c]);
      auto& r=result[c];
      r.index.resize(n); r.v.resize(n); r.u.resize(n); r.depth.resize(n); r.nearest.resize(n); r.visible.resize(n);
      for (std::size_t i=0;i<n;++i) {
        const auto& s=p.host_samples.data[offset+i];
        r.index[i]=s.index; r.v[i]=s.v; r.u[i]=s.u; r.depth[i]=s.depth; r.nearest[i]=s.nearest; r.visible[i]=s.visible;
      }
      offset+=n;
    }
    p.timing.host_unpack_ms=millis(std::chrono::steady_clock::now()-unpack_start);
    p.timing.upload_ms=elapsed(p.events[0],p.events[1]);
    p.timing.kernel_ms=elapsed(p.events[1],p.events[2]);
    p.timing.count_readback_ms=elapsed(p.events[2],p.events[3]);
    p.timing.download_ms=elapsed(p.events[4],p.events[5]);
    p.timing.upload_bytes=points*(3*sizeof(double)+sizeof(std::int64_t));
    p.timing.download_bytes=total*sizeof(Sample)+count*sizeof(int);
    p.timing.projected_points=total;
    p.timing.device_capacity_bytes=p.device_bytes();
    p.timing.wall_ms=millis(std::chrono::steady_clock::now()-started);
  } catch (...) {
    cudaStreamSynchronize(p.stream);
    throw;
  }
  return result;
}

AnnotationTiming CudaAnnotationWorkspace::last_timing() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->timing;
}

}  // namespace supermap_kernels
