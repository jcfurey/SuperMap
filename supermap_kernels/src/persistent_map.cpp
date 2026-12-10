#include "supermap_kernels/persistent_map.hpp"
#include "supermap_kernels/voxel_index.hpp"

#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace supermap_kernels {
namespace {
using Clock=std::chrono::steady_clock;
double ms(Clock::duration d){return std::chrono::duration<double,std::milli>(d).count();}
template<typename T> std::size_t bytes(const std::vector<T>& v){return v.capacity()*sizeof(T);}
void validate_region_counter(std::int64_t next){
  if(next<0||next>std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("invalid next region ID");
}
}  // namespace

std::size_t PersistentMapState::storage_bytes() const {
  return (graph?graph->storage_bytes():0)+bytes(cells)+bytes(captures)+bytes(input_map)+
    bytes(regions)+bytes(semantic)+bytes(confidence)+bytes(label_stamp);
}

PersistentMapUpdate advance_persistent_map(
  const std::shared_ptr<PersistentMapState>& previous,const double* world,std::size_t count,
  double voxel_size,std::size_t capacity,const SurfaceOptions& options,bool incremental,
  std::int64_t capture_id,double stamp,double ttl,std::int64_t next_region,PersistentGraphExecution execution) {
  if(!std::isfinite(stamp)||(previous&&stamp<previous->stamp)||!std::isfinite(ttl)||ttl<0)
    throw std::invalid_argument("invalid persistent map timestamp or TTL");
  validate_region_counter(next_region);
  const auto start=Clock::now();
  const auto old_n=previous?previous->size():0;
  if(previous&&(!previous->graph||previous->cells.size()%3||previous->graph->size()!=old_n||
    previous->captures.size()!=old_n||previous->regions.size()!=old_n||previous->semantic.size()!=old_n||
    previous->confidence.size()!=old_n||previous->label_stamp.size()!=old_n))
    throw std::invalid_argument("invalid prior persistent map commit");
  const auto* old_cells=previous?previous->cells.data():nullptr;
  const auto* old_points=previous?previous->graph->points.data():nullptr;
  auto scan=prepare_voxel_scan(world,count,old_cells,old_points,old_n,voxel_size,true,capacity);
  PersistentMapUpdate out;
  auto state=std::make_shared<PersistentMapState>();
  out.voxel_ms=ms(Clock::now()-start);
  const auto metadata_start=Clock::now();
  auto metadata=remap_voxel_metadata(scan.cells.size()/3,old_n,scan.old_index.data(),scan.new_index.data(),
    scan.old_index.size(),scan.current_map.data(),scan.current_map.size(),previous?previous->captures.data():nullptr,
    previous?previous->regions.data():nullptr,previous?previous->semantic.data():nullptr,
    previous?previous->confidence.data():nullptr,previous?previous->label_stamp.data():nullptr,capture_id,stamp,ttl);
  out.metadata_ms=ms(Clock::now()-metadata_start);
  out.surface=update_persistent_surface_owned(incremental&&previous?previous->graph:nullptr,std::move(scan.points),
    scan.old_index.data(),scan.new_index.data(),incremental&&previous?scan.old_index.size():0,options,.5,true,execution);
  const auto region_start=Clock::now();
  auto regions=assign_stable_regions(out.surface.snapshot->components.data(),metadata.old_regions.data(),
                                     scan.cells.size()/3,next_region);
  out.regions_ms=ms(Clock::now()-region_start);
  state->graph=out.surface.snapshot;state->cells=std::move(scan.cells);
  state->captures=std::move(metadata.captures);state->regions=std::move(regions.regions);
  state->semantic=std::move(metadata.semantic);state->confidence=std::move(metadata.confidence);
  state->label_stamp=std::move(metadata.label_stamp);state->input_map=std::move(scan.input_map);
  state->next_region=regions.next_region;state->stamp=stamp;
  out.previous_bytes=previous?previous->storage_bytes():0;
  // Shared unchanged graph is counted once in the overlap budget.
  if(previous&&previous->graph==state->graph)out.previous_bytes-=state->graph->storage_bytes();
  out.retained_bytes=state->storage_bytes();
  out.state=std::move(state);out.wall_ms=ms(Clock::now()-start);return out;
}

std::shared_ptr<PersistentMapState> adopt_persistent_map(
  std::shared_ptr<PersistentSurfaceSnapshot> graph,
  std::vector<std::int64_t>&& cells,std::vector<std::int64_t>&& captures,
  std::vector<std::int32_t>&& regions,std::vector<std::int32_t>&& semantic,
  std::vector<float>&& confidence,std::vector<double>&& label_stamp,
  std::vector<std::int64_t>&& input_map,std::int64_t next_region,double stamp) {
  validate_region_counter(next_region);
  const auto n=cells.size()/3;
  if(!graph||cells.size()%3||graph->size()!=n||captures.size()!=n||regions.size()!=n||semantic.size()!=n||
     confidence.size()!=n||label_stamp.size()!=n||(!std::isfinite(stamp)&&stamp!=-std::numeric_limits<double>::infinity()))
    throw std::invalid_argument("invalid corrected voxel commit");
  for(std::size_t i=1;i<n;++i) {
    const VoxelCell a{cells[3*(i-1)],cells[3*(i-1)+1],cells[3*(i-1)+2]},b{cells[3*i],cells[3*i+1],cells[3*i+2]};
    if(!(a<b))throw std::invalid_argument("corrected cells must be sorted and unique");
  }
  for(const auto i:input_map)if(i<-1||(i>=0&&static_cast<std::uint64_t>(i)>=n))
    throw std::invalid_argument("corrected input mapping out of range");
  auto state=std::make_shared<PersistentMapState>();
  state->graph=std::move(graph);state->cells=std::move(cells);state->captures=std::move(captures);
  state->regions=std::move(regions);state->semantic=std::move(semantic);state->confidence=std::move(confidence);
  state->label_stamp=std::move(label_stamp);state->input_map=std::move(input_map);
  state->next_region=next_region;state->stamp=stamp;return state;
}
}  // namespace supermap_kernels
