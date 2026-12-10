#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace supermap_kernels {

struct CudaSurfaceGraph {
  std::vector<double> normals;
  std::vector<std::uint8_t> reliable;
  std::vector<std::int32_t> rows,cols;
};
struct SurfaceTiming {
  double wall_ms=0,grid_ms=0,upload_ms=0,group_neighbors_ms=0,neighbors_ms=0,normals_ms=0,
         edges_ms=0,compact_ms=0,count_readback_ms=0,download_ms=0,unpack_ms=0;
  std::size_t upload_bytes=0,download_bytes=0,device_capacity_bytes=0;
};

// Full-snapshot graph probe. A single shared CPU grid supplies sparse
// candidate ranges; bounded nearest lists, normals, edges and compaction
// stay on the GPU. Output order matches the CPU per-point graph contract.
class CudaSurfaceWorkspace {
 public:
  explicit CudaSurfaceWorkspace(int device=0);
  ~CudaSurfaceWorkspace();
  CudaSurfaceWorkspace(const CudaSurfaceWorkspace&)=delete;
  CudaSurfaceWorkspace& operator=(const CudaSurfaceWorkspace&)=delete;
  CudaSurfaceGraph graph(const double* xyz,std::size_t points,double normal_radius,
                         double neighbor_radius,int max_neighbors,double cosine,double plane_tolerance);
  SurfaceTiming last_timing() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace supermap_kernels
