#pragma once

#include "supermap_kernels/persistent_graph.hpp"

namespace supermap_kernels {

// One fixed-size commit owns all compact voxel/evidence arrays and the
// corresponding immutable graph. Evidence can be updated under the mapper's
// existing single-writer lock, but array sizes/addresses never change.
struct PersistentMapState {
  std::shared_ptr<PersistentSurfaceSnapshot> graph;
  std::vector<std::int64_t> cells,captures,input_map;
  std::vector<std::int32_t> regions,semantic;
  std::vector<float> confidence;
  std::vector<double> label_stamp;
  std::int64_t next_region=1;
  double stamp=0;
  std::size_t size() const { return cells.size()/3; }
  std::size_t storage_bytes() const;
};
struct PersistentMapUpdate {
  std::shared_ptr<PersistentMapState> state;
  PersistentSurfaceUpdate surface;
  double wall_ms=0,voxel_ms=0,metadata_ms=0,regions_ms=0;
  std::size_t retained_bytes=0,previous_bytes=0;
};

// Stage a complete new map; the previous commit is never mutated.
// The numerical world transform and qualified observation policy remain
// with the caller; no input poses or evidence are inferred here.
PersistentMapUpdate advance_persistent_map(
  const std::shared_ptr<PersistentMapState>& previous,
  const double* world,std::size_t count,double voxel_size,std::size_t capacity,
  const SurfaceOptions& options,bool incremental,std::int64_t capture_id,double stamp,
  double ttl,std::int64_t next_region,PersistentGraphExecution execution={});

// Adopt a checked externally corrected compact commit. Graph computation and
// collision winner policy may be performed by the existing correction path.
std::shared_ptr<PersistentMapState> adopt_persistent_map(
  std::shared_ptr<PersistentSurfaceSnapshot> graph,
  std::vector<std::int64_t>&& cells,std::vector<std::int64_t>&& captures,
  std::vector<std::int32_t>&& regions,std::vector<std::int32_t>&& semantic,
  std::vector<float>&& confidence,std::vector<double>&& label_stamp,
  std::vector<std::int64_t>&& input_map,std::int64_t next_region,double stamp);

}  // namespace supermap_kernels
