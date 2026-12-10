#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace supermap_kernels::cuda_detail {

inline void check(cudaError_t error, const char* action) {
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

// Geometric growth avoids repeated allocator synchronization for slightly
// changing scan sizes. At most 50% spare capacity; allocate the exact request
// when an addition would overflow the element-count cap.
template<class T> std::size_t growth_capacity(std::size_t capacity, std::size_t count) {
  const auto cap=std::numeric_limits<std::size_t>::max()/sizeof(T);
  if (count>cap) throw std::invalid_argument("CUDA workspace buffer size overflow");
  return capacity<=cap-capacity/2 ? std::max(count,capacity+capacity/2) : count;
}

template<class T> struct DeviceBuffer {
  T* data = nullptr;
  std::size_t capacity = 0;
  void ensure(std::size_t count) {
    if (count <= capacity) return;
    count=growth_capacity<T>(capacity,count);
    T* fresh = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&fresh), count*sizeof(T)), "allocate CUDA workspace");
    if (data) {
      auto result = cudaFree(data);
      if (result != cudaSuccess) {
        cudaFree(fresh);
        check(result, "free old CUDA workspace");
      }
    }
    data = fresh;
    capacity = count;
  }
  void release() noexcept { if (data) cudaFree(data); data = nullptr; capacity = 0; }
};

// Pinned transfers are explicit and bounded by the compact result size.
template<class T> struct PinnedBuffer {
  T* data = nullptr;
  std::size_t capacity = 0;
  void ensure(std::size_t count) {
    if (count <= capacity) return;
    count=growth_capacity<T>(capacity,count);
    T* fresh = nullptr;
    check(cudaMallocHost(reinterpret_cast<void**>(&fresh), count*sizeof(T)), "allocate pinned annotation buffer");
    if (data) {
      auto result = cudaFreeHost(data);
      if (result != cudaSuccess) { cudaFreeHost(fresh); check(result, "free old pinned buffer"); }
    }
    data = fresh; capacity = count;
  }
  void release() noexcept { if (data) cudaFreeHost(data); data = nullptr; capacity = 0; }
};

}  // namespace supermap_kernels::cuda_detail
