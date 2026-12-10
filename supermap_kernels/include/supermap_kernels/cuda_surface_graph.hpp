#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "supermap_kernels/persistent_graph.hpp"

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
// Per-worker device workspace for a native persistent graph transaction.
// The CPU retains topology/provenance; only dirty halos and fresh geometry
// are offloaded. No second full grid build or map history on the device.
class CudaPersistentWorkspace final : public PersistentGraphAccelerator {
 public:
  explicit CudaPersistentWorkspace(int device=0,bool gpu_halo=true);
  ~CudaPersistentWorkspace() override;
  bool supports(std::size_t n,const SurfaceOptions& options) const override;
  bool accelerates_halo() const override;
  void prepare(const PersistentSurfaceSnapshot& out,const detail::Grid& grid,
               PersistentGraphTiming& timing) override;
  void mark_halo(const std::vector<double>& seeds,double radius,
                 std::vector<std::uint8_t>& dirty,PersistentGraphTiming& timing) override;
  FreshSurfaceEdges recalculate(PersistentSurfaceSnapshot& out,
      const std::vector<std::uint8_t>& normal_dirty,const std::vector<std::uint8_t>& edge_dirty,
      PersistentGraphTiming& timing) override;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace supermap_kernels
