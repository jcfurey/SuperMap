#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace supermap_kernels {
namespace detail { class Grid; }

struct SurfaceOptions {
  double normal_radius,neighbor_radius,cosine,plane_tolerance;
  int max_neighbors,min_region_voxels,workers;
};

// A complete immutable graph snapshot is owned by C++. The Python adapter
// shares read-only views of these arrays; the preceding snapshot survives
// until the caller's entire voxel/evidence transaction is committed.
struct PersistentSurfaceSnapshot {
  SurfaceOptions options{};
  std::vector<double> points,normals;
  std::unique_ptr<bool[]> reliable;
  std::vector<std::int32_t> rows,cols,components;
  // Nonempty contiguous directed row runs, in the existing edge order.
  // Used to count retained edges without scanning every endpoint twice.
  std::vector<std::size_t> edge_runs;
  // A spanning forest of actual directed graph edges, including unsupported
  // small components. Surviving tree edges seed the next exact connectivity
  // rebuild; removed tree edges are never carried across a transaction.
  std::vector<std::int32_t> forest_rows,forest_cols;
  std::shared_ptr<const detail::Grid> grid;
  std::size_t storage_bytes() const;
  std::size_t size() const {return points.size()/3;}
};
struct PersistentGraphTiming {
  double wall_ms=0,grid_ms=0,changes_ms=0,normal_halo_ms=0,edge_halo_ms=0,
         neighbors_ms=0,normals_ms=0,edges_ms=0,remap_ms=0,components_ms=0,
         gpu_prepare_ms=0,gpu_halo_ms=0,gpu_recalculate_ms=0,gpu_upload_ms=0,
         gpu_download_ms=0,gpu_group_ms=0,gpu_compact_ms=0;
  std::size_t normal_dirty=0,edge_dirty=0,grid_retained=0,
              component_forest_retained=0,component_edges_visited=0,retained_bytes=0,
              scratch_bytes_peak=0,edge_runs_retained=0,gpu_upload_bytes=0,
              gpu_download_bytes=0,gpu_device_capacity_bytes=0,gpu_pinned_capacity_bytes=0;
  bool local_components=false,used_gpu=false;
};
struct FreshSurfaceEdges {
  std::vector<std::int32_t> rows,cols;
  std::vector<std::size_t> runs;
};

// Optional accelerator interface; the C++ core itself has no CUDA
// dependency. The CPU owns dirty decisions, graph history and publication.
// A workspace is exclusively leased across a complete graph transaction.
class PersistentGraphAccelerator {
 public:
  virtual ~PersistentGraphAccelerator()=default;
  virtual bool supports(std::size_t n,const SurfaceOptions& options) const=0;
  virtual bool accelerates_halo() const=0;
  virtual void prepare(const PersistentSurfaceSnapshot& out,const detail::Grid& grid,
                       PersistentGraphTiming& timing)=0;
  virtual void mark_halo(const std::vector<double>& seeds,double radius,
                         std::vector<std::uint8_t>& dirty,PersistentGraphTiming& timing)=0;
  virtual FreshSurfaceEdges recalculate(PersistentSurfaceSnapshot& out,
      const std::vector<std::uint8_t>& normal_dirty,const std::vector<std::uint8_t>& edge_dirty,
      PersistentGraphTiming& timing)=0;
  std::mutex& transaction_mutex(){return mutex_;}
 private:
  std::mutex mutex_;
};
struct PersistentGraphExecution {
  PersistentGraphAccelerator* accelerator=nullptr;
  bool compact_edges=true;
};
struct PersistentSurfaceUpdate {
  std::shared_ptr<PersistentSurfaceSnapshot> snapshot;
  bool incremental=false;
  std::size_t dirty_voxels=0;
  PersistentGraphTiming timing;
};

// Prior match arrays describe identical voxel cells, not necessarily equal
// measured representatives. Null previous requests a full graph. Input
// storage remains untouched on any validation/allocation failure.
PersistentSurfaceUpdate update_persistent_surface(
  const std::shared_ptr<PersistentSurfaceSnapshot>& previous,
  const double* points,std::size_t n,const std::int64_t* old_index,const std::int64_t* new_index,
  std::size_t matches,const SurfaceOptions& options,double max_dirty_fraction=.5,bool reuse_state=true,
  PersistentGraphExecution execution={});
// The fused map transaction can move voxel representatives into the graph
// rather than allocate and copy another whole point array.
PersistentSurfaceUpdate update_persistent_surface_owned(
  const std::shared_ptr<PersistentSurfaceSnapshot>& previous,
  std::vector<double>&& points,const std::int64_t* old_index,const std::int64_t* new_index,
  std::size_t matches,const SurfaceOptions& options,double max_dirty_fraction=.5,bool reuse_state=true,
  PersistentGraphExecution execution={});

struct StableRegions {
  std::vector<std::int32_t> regions;
  std::int64_t next_region=1;
};
StableRegions assign_stable_regions(const std::int32_t* components,const std::int32_t* old_regions,
                                    std::size_t n,std::int64_t next_region);

struct VoxelMetadata {
  std::vector<std::int64_t> captures;
  std::vector<std::int32_t> old_regions,semantic;
  std::vector<float> confidence;
  std::vector<double> label_stamp;
};
VoxelMetadata remap_voxel_metadata(std::size_t n,std::size_t old_n,const std::int64_t* old_index,
  const std::int64_t* new_index,std::size_t matches,const std::int64_t* current_map,std::size_t current_count,
  const std::int64_t* captures,const std::int32_t* regions,const std::int32_t* semantic,
  const float* confidence,const double* label_stamp,std::int64_t capture_id,double stamp,double ttl);

}  // namespace supermap_kernels
