#pragma once

#include "supermap_kernels/point_transform.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace supermap_kernels {

struct CloudField {
  std::size_t offset;
  int datatype;  // sensor_msgs PointField codes, scalar only
};
struct CloudLayout {
  std::size_t width,height,point_step,row_step;
  bool big_endian;
  std::array<CloudField,3> xyz;
};

// Owned first-to-last finite returns, including organized row padding.
// Homogeneous mode appends exactly 1.0 for the calibrated BLAS transform.
std::vector<double> decode_object_cloud(const std::uint8_t* data,std::size_t bytes,
                                        const CloudLayout& layout,bool homogeneous=false);

// Apply range limits to the measured depth image *after* visibility and
// nearest-return selection. Zero means unknown. A zero maximum is unbounded.
void filter_depth(const double* input, std::size_t n, double low, double high, double* output);
void filter_depth(const float* input, std::size_t n, double low, double high, float* output);

struct ObjectDepthOptions {
  std::int32_t width,height,grid_px,max_px;
  double focal,radius_m,gap_m;
};
struct ObjectDepthTiming {
  double wall_ms=0,project_ms=0,nearest_ms=0,footprint_ms=0,filter_ms=0,
         upload_ms=0,kernel_ms=0,download_ms=0,scatter_ms=0;
  std::size_t projected=0,surviving=0,upload_bytes=0,download_bytes=0,
              scratch_bytes=0,device_capacity_bytes=0,pinned_capacity_bytes=0;
};

// The two image rows of the camera matrix, including any skew. The
// denominator is measured optical-axis depth.
struct DepthCalibration {
  double rows[6];
  DotMode mode;
};

// The caller supplies a fresh zero-filled image. Output comprises only
// measured surviving returns. The original preprojected API remains
// available alongside direct calibrated XYZ rasterization.
class ObjectDepthRasterizer {
 public:
  virtual ~ObjectDepthRasterizer()=default;
  void rasterize(const double* hx,const double* hy,const double* z,std::size_t n,
                 const ObjectDepthOptions& options,double* depth);
  void rasterize_points(const double* xyz,std::size_t n,const DepthCalibration& calibration,
                        const ObjectDepthOptions& options,double* depth);
  virtual ObjectDepthTiming last_timing() const=0;
 protected:
  struct Input {
    const double *hx,*hy,*z,*xyz;
    const DepthCalibration* calibration;
    double depth(std::size_t i) const {return xyz ? xyz[3*i+2] : z[i];}
  };
  virtual void rasterize_impl(const Input& in,std::size_t n,const ObjectDepthOptions& options,
                              double* depth)=0;
};
void validate_object_depth(const double* hx,const double* hy,const double* z,std::size_t n,
                           const ObjectDepthOptions& options,const double* depth);
class CpuObjectDepthWorkspace final : public ObjectDepthRasterizer {
 public:
  CpuObjectDepthWorkspace();
  ~CpuObjectDepthWorkspace() override;
  ObjectDepthTiming last_timing() const override;
 private:
  void rasterize_impl(const Input& in,std::size_t n,const ObjectDepthOptions& options,
                      double* depth) override;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
class CudaObjectDepthWorkspace final : public ObjectDepthRasterizer {
 public:
  explicit CudaObjectDepthWorkspace(int device=0);
  ~CudaObjectDepthWorkspace() override;
  ObjectDepthTiming last_timing() const override;
 private:
  void rasterize_impl(const Input& in,std::size_t n,const ObjectDepthOptions& options,
                      double* depth) override;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace supermap_kernels
