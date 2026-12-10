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

// Query canonical, non-overlapping runs only for the compacted visible
// returns. One 64-bit word carries all detection memberships, preserving
// overlapping masks (the host still resolves ground/foreground/conflicts).
__global__ void associate_masks(const Sample* samples, const int* selected_count,
                                int width, const std::uint32_t* runs,
                                const std::uint32_t* offsets, unsigned masks,
                                std::uint64_t* membership) {
  const auto n=static_cast<std::size_t>(*selected_count);
  for (std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;
       i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    std::uint64_t bits=0;
    if (samples[i].visible) {
      const auto p=static_cast<std::uint32_t>(pixel(samples[i],width));
      for (unsigned d=0;d<masks;++d) {
        const auto first=offsets[d], end=offsets[d+1];
        if (first==end || p<runs[2*static_cast<std::size_t>(first)] ||
            p>=runs[2*static_cast<std::size_t>(end-1)]+runs[2*static_cast<std::size_t>(end-1)+1]) continue;
        auto lo=first,hi=end;
        while (lo<hi) {
          const auto mid=lo+(hi-lo)/2;
          if (runs[2*static_cast<std::size_t>(mid)]<=p) lo=mid+1;
          else hi=mid;
        }
        if (lo>first) {
          const auto k=2*static_cast<std::size_t>(lo-1);
          if (p-runs[k]<runs[k+1]) bits|=std::uint64_t{1}<<d;
        }
      }
    }
    membership[i]=bits;
  }
}

struct MaskBatch {
  std::vector<std::uint32_t> runs, offsets;
  std::vector<std::size_t> run_base,offset_base;
  std::vector<unsigned> counts;
  std::size_t masks=0;
};

MaskBatch validate_masks(const PackedCameraMasks* masks,const PinholeCamera* cameras,std::size_t count) {
  MaskBatch batch;
  batch.run_base.resize(count); batch.offset_base.resize(count); batch.counts.resize(count);
  if (!masks) return batch;
  for (std::size_t c=0;c<count;++c) {
    const auto& input=masks[c];
    if (input.offsets.empty()) {
      if (!input.runs.empty()) throw std::invalid_argument("disabled camera mask array has runs");
      continue;
    }
    const auto pixels=static_cast<std::uint64_t>(cameras[c].width)*cameras[c].height;
    if (pixels>std::numeric_limits<std::uint32_t>::max() || input.offsets.size()>65 ||
        input.runs.size()%2 || input.offsets.front()!=0 || input.offsets.back()!=input.runs.size()/2)
      throw std::invalid_argument("invalid CUDA mask layout");
    for (std::size_t d=0;d+1<input.offsets.size();++d) {
      const auto first=input.offsets[d], end=input.offsets[d+1];
      if (first>end || end>input.runs.size()/2) throw std::invalid_argument("invalid mask offsets");
      std::uint64_t previous_end=0;
      for (auto i=first;i<end;++i) {
        const auto k=2*static_cast<std::size_t>(i);
        const std::uint64_t start=input.runs[k],length=input.runs[k+1];
        if (!length || start<previous_end || start>pixels || length>pixels-start)
          throw std::invalid_argument("CUDA masks require sorted nonoverlapping in-image runs");
        previous_end=start+length;
      }
    }
    const auto n=static_cast<unsigned>(input.offsets.size()-1);
    if (!n) continue;
    batch.run_base[c]=batch.runs.size(); batch.offset_base[c]=batch.offsets.size(); batch.counts[c]=n;
    batch.runs.insert(batch.runs.end(),input.runs.begin(),input.runs.end());
    batch.offsets.insert(batch.offsets.end(),input.offsets.begin(),input.offsets.end());
    batch.masks+=n;
  }
  return batch;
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
    mask_runs.release(); mask_offsets.release(); membership.release(); host_membership.release();
    for (auto event : events) if (event) cudaEventDestroy(event);
    if (stream) cudaStreamDestroy(stream);
    cudaSetDevice(previous);
  }
  std::size_t device_bytes() const {
    return xyz.capacity*sizeof(double)+map.capacity*sizeof(std::int64_t)+
      (samples.capacity+compact.capacity)*sizeof(Sample)+valid.capacity+image.capacity*sizeof(DepthBits)+
      counts.capacity*sizeof(int)+scratch.capacity+
      (mask_runs.capacity+mask_offsets.capacity)*sizeof(std::uint32_t)+membership.capacity*sizeof(std::uint64_t);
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
  DeviceBuffer<std::uint32_t> mask_runs,mask_offsets;
  DeviceBuffer<std::uint64_t> membership;
  PinnedBuffer<std::uint64_t> host_membership;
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
  return project_with_masks(xyz,input_map,points,cameras,count,radius_m,max_px,tolerance,gap_m,nullptr);
}

std::vector<CameraProjection> CudaAnnotationWorkspace::project_with_masks(
    const double* xyz, const std::int64_t* input_map, std::size_t points, const PinholeCamera* cameras,
    std::size_t count, double radius_m, std::int64_t max_px, double tolerance, double gap_m,
    const PackedCameraMasks* masks) {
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
  const auto mask_batch=validate_masks(masks,cameras,count);
  std::lock_guard<std::mutex> lock(impl_->mutex);
  auto& p=*impl_;
  p.timing={};
  std::vector<CameraProjection> result(count);
  for (std::size_t c=0;c<count;++c) result[c].has_mask_bits=mask_batch.counts[c]>0;
  if (!count || !points) { p.timing.device_capacity_bytes=p.device_bytes(); return result; }
  DeviceGuard guard(p.device);
  p.xyz.ensure(3*points); p.map.ensure(points); p.samples.ensure(points); p.valid.ensure(points);
  p.compact.ensure(points*count); p.image.ensure(largest_image); p.counts.ensure(count); p.host_counts.ensure(count);
  if (mask_batch.masks) {
    p.mask_runs.ensure(std::max<std::size_t>(1,mask_batch.runs.size()));
    p.mask_offsets.ensure(mask_batch.offsets.size()); p.membership.ensure(points*count);
  }
  std::size_t scratch_bytes=0;
  check(cub::DeviceSelect::Flagged(nullptr,scratch_bytes,p.samples.data,p.valid.data,p.compact.data,p.counts.data,
                                   static_cast<int>(points),p.stream),"size stable compaction scratch");
  p.scratch.ensure(std::max<std::size_t>(1,scratch_bytes));
  const auto blocks=static_cast<unsigned>(std::min<std::size_t>((points-1)/256+1,65535));
  try {
    check(cudaEventRecord(p.events[0],p.stream),"record upload start");
    check(cudaMemcpyAsync(p.xyz.data,xyz,3*points*sizeof(double),cudaMemcpyHostToDevice,p.stream),"upload scan points");
    check(cudaMemcpyAsync(p.map.data,input_map,points*sizeof(std::int64_t),cudaMemcpyHostToDevice,p.stream),"upload valid map indices");
    if (mask_batch.masks) {
      if (!mask_batch.runs.empty()) check(cudaMemcpyAsync(p.mask_runs.data,mask_batch.runs.data(),
          mask_batch.runs.size()*sizeof(std::uint32_t),cudaMemcpyHostToDevice,p.stream),"upload canonical mask spans");
      check(cudaMemcpyAsync(p.mask_offsets.data,mask_batch.offsets.data(),
          mask_batch.offsets.size()*sizeof(std::uint32_t),cudaMemcpyHostToDevice,p.stream),"upload mask offsets");
    }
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
      if (mask_batch.counts[c]) {
        associate_masks<<<blocks,256,0,p.stream>>>(p.compact.data+c*points,p.counts.data+c,camera.width,
            p.mask_runs.data+mask_batch.run_base[c],p.mask_offsets.data+mask_batch.offset_base[c],
            mask_batch.counts[c],p.membership.data+c*points);
        check(cudaGetLastError(),"associate compact visible points with packed masks");
      }
    }
    check(cudaEventRecord(p.events[2],p.stream),"record compaction end");
    check(cudaMemcpyAsync(p.host_counts.data,p.counts.data,count*sizeof(int),cudaMemcpyDeviceToHost,p.stream),"read compact counts");
    check(cudaEventRecord(p.events[3],p.stream),"record count readback");
    check(cudaStreamSynchronize(p.stream),"wait for compact counts");
    std::size_t total=0, masked_total=0;
    for (std::size_t c=0;c<count;++c) {
      const auto n=p.host_counts.data[c];
      if (n<0 || static_cast<std::size_t>(n)>points) throw std::runtime_error("invalid CUDA compact count");
      total+=static_cast<std::size_t>(n);
      if (mask_batch.counts[c]) masked_total+=static_cast<std::size_t>(n);
    }
    p.host_samples.ensure(total);
    p.host_membership.ensure(masked_total);
    check(cudaEventRecord(p.events[4],p.stream),"record compact download start");
    std::size_t offset=0, masked_offset=0;
    for (std::size_t c=0;c<count;++c) {
      const auto n=static_cast<std::size_t>(p.host_counts.data[c]);
      if (n) check(cudaMemcpyAsync(p.host_samples.data+offset,p.compact.data+c*points,n*sizeof(Sample),
                                   cudaMemcpyDeviceToHost,p.stream),"download valid projected samples");
      if (n && mask_batch.counts[c]) {
        check(cudaMemcpyAsync(p.host_membership.data+masked_offset,p.membership.data+c*points,n*sizeof(std::uint64_t),
                             cudaMemcpyDeviceToHost,p.stream),"download compact membership bits");
        masked_offset+=n;
      }
      offset+=n;
    }
    check(cudaEventRecord(p.events[5],p.stream),"record compact download end");
    check(cudaStreamSynchronize(p.stream),"wait for compact projections");
    const auto unpack_start=std::chrono::steady_clock::now();
    offset=0; masked_offset=0;
    for (std::size_t c=0;c<count;++c) {
      const auto n=static_cast<std::size_t>(p.host_counts.data[c]);
      auto& r=result[c];
      r.index.resize(n); r.v.resize(n); r.u.resize(n); r.depth.resize(n); r.nearest.resize(n); r.visible.resize(n);
      for (std::size_t i=0;i<n;++i) {
        const auto& s=p.host_samples.data[offset+i];
        r.index[i]=s.index; r.v[i]=s.v; r.u[i]=s.u; r.depth[i]=s.depth; r.nearest[i]=s.nearest; r.visible[i]=s.visible;
      }
      if (n && r.has_mask_bits) {
        r.mask_bits.assign(p.host_membership.data+masked_offset,p.host_membership.data+masked_offset+n);
        masked_offset+=n;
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
    p.timing.mask_upload_bytes=(mask_batch.runs.size()+mask_batch.offsets.size())*sizeof(std::uint32_t);
    p.timing.mask_download_bytes=masked_total*sizeof(std::uint64_t);
    p.timing.upload_bytes+=p.timing.mask_upload_bytes;
    p.timing.download_bytes+=p.timing.mask_download_bytes;
    p.timing.masks=mask_batch.masks;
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
