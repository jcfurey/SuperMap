#include "supermap_kernels/cuda_projection.hpp"
#include "pinhole_math.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>

namespace supermap_kernels {
namespace {

void check(cudaError_t error, const char* action) {
  if (error != cudaSuccess) throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(error));
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    check(cudaGetDevice(&previous_), "get CUDA device");
    if (previous_ != device) {
      check(cudaSetDevice(device), "select CUDA device");
      changed_ = true;
    }
  }
  ~DeviceGuard() { if (changed_) cudaSetDevice(previous_); }
 private:
  int previous_ = 0;
  bool changed_ = false;
};

template<class T> struct DeviceBuffer {
  T* data = nullptr;
  std::size_t capacity = 0;
  void ensure(std::size_t count) {
    if (count <= capacity) return;
    T* fresh = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&fresh), count*sizeof(T)), "allocate projection workspace");
    if (data) {
      auto result = cudaFree(data);
      if (result != cudaSuccess) {
        cudaFree(fresh);
        check(result, "free old projection workspace");
      }
    }
    data = fresh;
    capacity = count;
  }
  void release() noexcept { if (data) cudaFree(data); data = nullptr; capacity = 0; }
};

__global__ void projection_kernel(const double* xyz, std::size_t points, const PinholeCamera* cameras,
                                  std::size_t total, std::int32_t* u, std::int32_t* v, double* depth) {
  for (std::size_t k = blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;
       k < total; k += static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    const std::size_t c = k/points, i = k%points;
    detail::project_one(xyz+3*i, cameras[c], u[k], v[k], depth[k]);
  }
}

}  // namespace

struct CudaProjectionWorkspace::Impl {
  explicit Impl(int chosen) : device(chosen) {
    DeviceGuard guard(device);
    try {
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create projection stream");
      for (auto& event : events) check(cudaEventCreate(&event), "create projection timing event");
    } catch (...) {
      for (auto event : events) if (event) cudaEventDestroy(event);
      if (stream) cudaStreamDestroy(stream);
      throw;
    }
  }
  ~Impl() {
    int previous;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
    if (stream) cudaStreamSynchronize(stream);
    xyz.release(); cameras.release(); u.release(); v.release(); depth.release();
    for (auto event : events) if (event) cudaEventDestroy(event);
    if (stream) cudaStreamDestroy(stream);
    cudaSetDevice(previous);
  }
  int device;
  cudaStream_t stream = nullptr;
  cudaEvent_t events[4] = {};
  DeviceBuffer<double> xyz, depth;
  DeviceBuffer<PinholeCamera> cameras;
  DeviceBuffer<std::int32_t> u, v;
  mutable std::mutex mutex;
  ProjectionTiming timing;
};

bool cuda_projection_available() noexcept {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

CudaProjectionWorkspace::CudaProjectionWorkspace(int device) {
  int count = 0;
  check(cudaGetDeviceCount(&count), "enumerate CUDA devices");
  if (device < 0 || device >= count) throw std::invalid_argument("CUDA projection device is unavailable");
  impl_ = std::make_unique<Impl>(device);
}
CudaProjectionWorkspace::~CudaProjectionWorkspace() = default;

void CudaProjectionWorkspace::project(const double* xyz, std::size_t points, const PinholeCamera* cameras,
                                      std::size_t count, std::int32_t* u, std::int32_t* v, double* depth) {
  const auto total = validate_projection(xyz, points, cameras, count, u, v, depth);
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->timing = {};
  if (!total) return;
  DeviceGuard guard(impl_->device);
  auto& p = *impl_;
  p.xyz.ensure(3*points); p.cameras.ensure(count);
  p.u.ensure(total); p.v.ensure(total); p.depth.ensure(total);
  try {
    check(cudaEventRecord(p.events[0], p.stream), "record projection upload start");
    check(cudaMemcpyAsync(p.xyz.data, xyz, 3*points*sizeof(double), cudaMemcpyHostToDevice, p.stream), "upload points");
    check(cudaMemcpyAsync(p.cameras.data, cameras, count*sizeof(PinholeCamera), cudaMemcpyHostToDevice, p.stream), "upload cameras");
    check(cudaEventRecord(p.events[1], p.stream), "record projection kernel start");
    const unsigned blocks = static_cast<unsigned>(std::min<std::size_t>((total-1)/256+1, 65535));
    projection_kernel<<<blocks, 256, 0, p.stream>>>(p.xyz.data, points, p.cameras.data, total,
                                                   p.u.data, p.v.data, p.depth.data);
    check(cudaGetLastError(), "launch projection kernel");
    check(cudaEventRecord(p.events[2], p.stream), "record projection download start");
    check(cudaMemcpyAsync(u, p.u.data, total*sizeof(*u), cudaMemcpyDeviceToHost, p.stream), "download u pixels");
    check(cudaMemcpyAsync(v, p.v.data, total*sizeof(*v), cudaMemcpyDeviceToHost, p.stream), "download v pixels");
    check(cudaMemcpyAsync(depth, p.depth.data, total*sizeof(*depth), cudaMemcpyDeviceToHost, p.stream), "download depth");
    check(cudaEventRecord(p.events[3], p.stream), "record projection end");
    check(cudaStreamSynchronize(p.stream), "wait for projection");
    check(cudaEventElapsedTime(&p.timing.upload_ms, p.events[0], p.events[1]), "measure upload");
    check(cudaEventElapsedTime(&p.timing.kernel_ms, p.events[1], p.events[2]), "measure kernel");
    check(cudaEventElapsedTime(&p.timing.download_ms, p.events[2], p.events[3]), "measure download");
  } catch (...) {
    // Do not return to a caller whose buffers are still in use by DMA.
    cudaStreamSynchronize(p.stream);
    throw;
  }
}

ProjectionTiming CudaProjectionWorkspace::last_timing() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->timing;
}

}  // namespace supermap_kernels
