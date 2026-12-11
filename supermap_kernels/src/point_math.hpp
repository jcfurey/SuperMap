#pragma once

#include "supermap_kernels/point_transform.hpp"
#include <cmath>

#if defined(__CUDACC__)
#define SM_POINT_INLINE __host__ __device__ __forceinline__
#elif defined(__GNUC__)
#define SM_POINT_INLINE inline __attribute__((always_inline))
#else
#define SM_POINT_INLINE inline
#endif

namespace supermap_kernels::detail {

template<DotMode mode>
SM_POINT_INLINE double dot3(const double* row, double x, double y, double z) {
  // GEMM accumulates from +0. Starting with a bare negative-zero product
  // would otherwise change the sign bits of coordinates on an axis.
  if constexpr (mode == DotMode::Fused) {
    return fma(row[2], z, fma(row[1], y, fma(row[0], x, 0.)));
  }
  return ((0. + row[0]*x) + row[1]*y) + row[2]*z;
}

}  // namespace supermap_kernels::detail
#undef SM_POINT_INLINE
