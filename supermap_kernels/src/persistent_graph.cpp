#include "supermap_kernels/persistent_graph.hpp"
#include "spatial_grid.hpp"
#include "surface_math.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace supermap_kernels {
namespace {
using Clock=std::chrono::steady_clock;
using detail::Grid;using detail::squared_distance;
using Range=std::pair<std::size_t,std::size_t>;
using Neighbors=std::vector<std::pair<double,std::int64_t>>;
using Byte=std::uint8_t;
double ms(Clock::duration d){return std::chrono::duration<double,std::milli>(d).count();}
int threads_for(int requested,std::size_t work,std::size_t threshold=16384){
#ifdef _OPENMP
  return work<threshold?1:requested>0?requested:omp_get_max_threads();
#else
  (void)requested;(void)work;(void)threshold;return 1;
#endif
}
void validate_options(const SurfaceOptions& o){
  if(!(o.normal_radius>0)||!(o.neighbor_radius>0)||!std::isfinite(o.normal_radius)||!std::isfinite(o.neighbor_radius)||
     !std::isfinite(o.cosine)||o.cosine<0||o.cosine>1||!(o.plane_tolerance>0)||!std::isfinite(o.plane_tolerance)||
     o.max_neighbors<1||o.min_region_voxels<1||!(o.workers==-1||o.workers>0))
    throw std::invalid_argument("invalid persistent surface graph options");
}
void validate_points(const double* xyz,std::size_t n,double radius){
  if((n&&!xyz)||n>static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
    throw std::invalid_argument("invalid persistent surface point count");
  for(std::size_t i=0;i<3*n;++i)if(!(std::abs(xyz[i])<1e18*radius))
    throw std::invalid_argument("surface points must be finite and within grid range");
}
void validate_matches(const std::int64_t* old,const std::int64_t* current,std::size_t count,std::size_t old_n,std::size_t n){
  if(count&&(!old||!current))throw std::invalid_argument("invalid retained voxel matches");
  for(std::size_t i=0;i<count;++i){
    if(old[i]<0||static_cast<std::uint64_t>(old[i])>=old_n||current[i]<0||static_cast<std::uint64_t>(current[i])>=n||
       (i&&(old[i]<=old[i-1]||current[i]<=current[i-1])))throw std::invalid_argument("expected sorted unique retained voxel matches");
  }
}
bool same_options(const SurfaceOptions& a,const SurfaceOptions& b){
  return a.normal_radius==b.normal_radius&&a.neighbor_radius==b.neighbor_radius&&a.cosine==b.cosine&&
         a.plane_tolerance==b.plane_tolerance&&a.max_neighbors==b.max_neighbors&&a.min_region_voxels==b.min_region_voxels;
}
std::size_t count_set(const std::vector<Byte>& flags){return static_cast<std::size_t>(std::count(flags.begin(),flags.end(),Byte{1}));}

// Query only occupied current-grid groups touched by a seed neighborhood.
// Both grids use the SAME largest search radius; strict distance checks
// retain the original smaller-radius halo semantics exactly.
void mark_halo(const Grid& current,const std::vector<double>& seeds,double grid_radius,double radius,
               std::vector<Byte>& dirty,int workers){
  if(seeds.empty())return;
  const Grid seed_grid(seeds.data(),static_cast<std::int64_t>(seeds.size()/3),grid_radius,true);
  std::vector<Byte> candidate(dirty.size(),0);
  std::vector<Range> ranges;
  for(const auto& group:seed_grid.groups()){
    current.neighbourhood(group.cell,ranges);
    for(const auto& range:ranges)candidate[range.first]=1;
  }
  std::vector<std::size_t> affected;
  std::size_t work=0;
  for(std::size_t g=0;g<current.groups().size();++g){
    const auto& group=current.groups()[g];if(candidate[group.begin]){affected.push_back(g);work+=group.end-group.begin;}
  }
  const double r2=radius*radius;const int threads=threads_for(workers,work);
#pragma omp parallel num_threads(threads)
  {
    std::vector<Range> neighbors;
#pragma omp for schedule(dynamic,8)
    for(std::int64_t g=0;g<static_cast<std::int64_t>(affected.size());++g){
      const auto& group=current.groups()[affected[g]];seed_grid.neighbourhood(group.cell,neighbors);
      for(auto slot=group.begin;slot<group.end;++slot){
        const auto i=current.point_index(slot);if(dirty[i])continue;
        const auto* q=current.coords(slot);bool hit=false;
        for(const auto& range:neighbors){
          for(auto j=range.first;j<range.second;++j)if(squared_distance(seed_grid.coords(j),q)<r2){hit=true;break;}
          if(hit)break;
        }
        dirty[i]=hit;
      }
    }
  }
}

// All query rows remain in original point index order. Spatial groups
// determine work scheduling only; nearest lists use (d^2,index) ties.
using FreshEdges=FreshSurfaceEdges;
FreshEdges recalculate(PersistentSurfaceSnapshot& out,const Grid& grid,
                       const std::vector<Byte>& normal_dirty,const std::vector<Byte>& edge_dirty,
                       PersistentGraphTiming& timing,bool compact){
  const auto n=out.size();const auto& opts=out.options;
  const auto k=std::min(n,static_cast<std::size_t>(opts.max_neighbors));
  std::vector<std::int32_t> slot(n,-1),queries,normal_index,edge_index;
  for(std::size_t i=0;i<n;++i){
    if(normal_dirty[i]||edge_dirty[i]){slot[i]=static_cast<std::int32_t>(queries.size());queries.push_back(i);}
    if(normal_dirty[i])normal_index.push_back(i);
    if(edge_dirty[i])edge_index.push_back(i);
  }
  if(queries.empty())return {};
  if(k&&queries.size()>std::numeric_limits<std::size_t>::max()/k/sizeof(std::int32_t))throw std::invalid_argument("surface neighbor storage overflow");
  std::vector<std::int32_t> lists(queries.size()*k);
  std::vector<std::uint32_t> normals_count(queries.size()),edges_count(queries.size());
  const auto start=Clock::now();const double nr2=opts.normal_radius*opts.normal_radius,er2=opts.neighbor_radius*opts.neighbor_radius,r2=std::max(nr2,er2);
  const int threads=threads_for(opts.workers,queries.size());
#pragma omp parallel num_threads(threads)
  {
    Neighbors found;std::vector<Range> ranges;
#pragma omp for schedule(dynamic,8)
    for(std::int64_t g=0;g<static_cast<std::int64_t>(grid.groups().size());++g){
      const auto& group=grid.groups()[g];
      bool used=false;for(auto j=group.begin;j<group.end;++j)if(slot[grid.point_index(j)]>=0){used=true;break;}
      if(!used)continue;
      grid.neighbourhood(group.cell,ranges);
      for(auto j=group.begin;j<group.end;++j){
        const auto a=grid.point_index(j);const auto i=slot[a];if(i<0)continue;
        const auto* q=grid.coords(j);found.clear();
        for(const auto& range:ranges)for(auto b=range.first;b<range.second;++b){
          const double distance=squared_distance(grid.coords(b),q);
          if(distance<r2)found.emplace_back(distance,grid.point_index(b));
        }
        if(found.size()>k){std::nth_element(found.begin(),found.begin()+static_cast<std::ptrdiff_t>(k),found.end());found.resize(k);}
        std::sort(found.begin(),found.end());
        std::uint32_t nc=0,ec=0;for(std::size_t l=0;l<found.size();++l){
          lists[static_cast<std::size_t>(i)*k+l]=static_cast<std::int32_t>(found[l].second);nc+=found[l].first<nr2;ec+=found[l].first<er2;
        }
        normals_count[i]=nc;edges_count[i]=ec;
      }
    }
  }
  timing.neighbors_ms=ms(Clock::now()-start);const auto normal_start=Clock::now();
#pragma omp parallel for num_threads(threads) schedule(dynamic,256)
  for(std::int64_t i=0;i<static_cast<std::int64_t>(normal_index.size());++i){
    const auto a=normal_index[i],q=slot[a];const auto* list=lists.data()+static_cast<std::size_t>(q)*k;
    detail::normal_from(out.points.data(),normals_count[q],[&](std::size_t j){return static_cast<std::int64_t>(list[j]);},out.normals.data()+3*a,out.reliable.get()+a);
  }
  timing.normals_ms=ms(Clock::now()-normal_start);const auto edge_start=Clock::now();
  std::vector<std::int32_t> kept(compact?0:edge_index.size()*k);std::vector<std::size_t> offsets(edge_index.size()+1,0);
#pragma omp parallel for num_threads(threads) schedule(dynamic,256)
  for(std::int64_t i=0;i<static_cast<std::int64_t>(edge_index.size());++i){
    const auto a=edge_index[i],q=slot[a];auto* list=lists.data()+static_cast<std::size_t>(q)*k;
    auto* target=compact?list:kept.data()+static_cast<std::size_t>(i)*k;
    std::size_t count=0;
    for(std::uint32_t j=0;j<edges_count[q];++j){const auto b=list[j];
      if(b!=a&&detail::keep_edge(out.points.data(),out.normals.data(),out.reliable.get(),a,b,opts.cosine,opts.plane_tolerance))target[count++]=b;}
    offsets[i+1]=count;
  }
  std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());FreshEdges fresh;fresh.rows.resize(offsets.back());fresh.cols.resize(offsets.back());
#pragma omp parallel for num_threads(threads) schedule(static)
  for(std::int64_t i=0;i<static_cast<std::int64_t>(edge_index.size());++i)for(auto j=offsets[i];j<offsets[i+1];++j){
    fresh.rows[j]=edge_index[i];
    const auto* target=compact?lists.data()+static_cast<std::size_t>(slot[edge_index[i]])*k:kept.data()+static_cast<std::size_t>(i)*k;
    fresh.cols[j]=target[j-offsets[i]];}
  if(compact){
    fresh.runs.reserve(edge_index.size()+1);fresh.runs.push_back(0);
    for(std::size_t i=0;i<edge_index.size();++i)if(offsets[i+1]>offsets[i])fresh.runs.push_back(offsets[i+1]);
  }
  timing.edges_ms=ms(Clock::now()-edge_start);
  timing.scratch_bytes_peak=std::max(timing.scratch_bytes_peak,
    (slot.capacity()+queries.capacity()+normal_index.capacity()+edge_index.capacity()+lists.capacity()+
     kept.capacity()+fresh.rows.capacity()+fresh.cols.capacity())*sizeof(std::int32_t)+
    (normals_count.capacity()+edges_count.capacity())*sizeof(std::uint32_t)+(offsets.capacity()+fresh.runs.capacity())*sizeof(std::size_t));
  return fresh;
}

// Stable remap of old surviving edges followed by fresh rows, exactly the
// previous incremental graph ordering. Native ownership avoids Python
// array conversions and repeated validation of already-owned endpoints.
void remap_edges(PersistentSurfaceSnapshot& out,const PersistentSurfaceSnapshot& old,
                 const std::vector<std::int32_t>& mapping,const std::vector<Byte>& dirty,FreshEdges&& fresh,int workers){
  constexpr std::size_t chunk=65536;const auto e=old.rows.size(),chunks=(e+chunk-1)/chunk;
  std::vector<std::size_t> offsets(chunks+1,0);const int threads=threads_for(workers,e,1u<<20);
#pragma omp parallel for num_threads(threads) schedule(static)
  for(std::int64_t b=0;b<static_cast<std::int64_t>(chunks);++b){std::size_t count=0;
    for(auto i=static_cast<std::size_t>(b)*chunk;i<std::min(e,(static_cast<std::size_t>(b)+1)*chunk);++i){
      const auto a=mapping[old.rows[i]],d=mapping[old.cols[i]];count+=a>=0&&d>=0&&!dirty[a];}
    offsets[b+1]=count;}
  std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());const auto total=offsets.back()+fresh.rows.size();
  out.rows.resize(total);out.cols.resize(total);
#pragma omp parallel for num_threads(threads) schedule(static)
  for(std::int64_t b=0;b<static_cast<std::int64_t>(chunks);++b){auto o=offsets[b];
    for(auto i=static_cast<std::size_t>(b)*chunk;i<std::min(e,(static_cast<std::size_t>(b)+1)*chunk);++i){
      const auto a=mapping[old.rows[i]],d=mapping[old.cols[i]];if(a>=0&&d>=0&&!dirty[a]){out.rows[o]=a;out.cols[o++]=d;}}}
  std::copy(fresh.rows.begin(),fresh.rows.end(),out.rows.begin()+offsets.back());
  std::copy(fresh.cols.begin(),fresh.cols.end(),out.cols.begin()+offsets.back());
}

// Preserve exact row order. Unchanged retained rows have no vanished
// endpoints (a removed/moved neighbor would seed their edge halo). Check
// this invariant while copying columns; fall back to the general two-pass
// remap on any unexpected endpoint without publishing partial output.
bool remap_edge_runs(PersistentSurfaceSnapshot& out,const PersistentSurfaceSnapshot& old,
                     const std::vector<std::int32_t>& mapping,const std::vector<Byte>& dirty,
                     const FreshEdges& fresh,int workers,PersistentGraphTiming& timing){
  if(old.edge_runs.empty()||old.edge_runs.back()!=old.rows.size())return false;
  std::vector<std::size_t> retained;
  retained.reserve(old.edge_runs.size());
  out.edge_runs.clear();out.edge_runs.reserve(old.edge_runs.size()+fresh.runs.size());out.edge_runs.push_back(0);
  for(std::size_t i=0;i+1<old.edge_runs.size();++i) {
    const auto start=old.edge_runs[i],end=old.edge_runs[i+1];
    const auto a=mapping[old.rows[start]];
    if(a<0||dirty[a])continue;
    retained.push_back(i);
    out.edge_runs.push_back(out.edge_runs.back()+end-start);
  }
  const auto old_edges=out.edge_runs.back();
  out.rows.resize(old_edges+fresh.rows.size());out.cols.resize(old_edges+fresh.cols.size());
  int invalid=0;const int threads=threads_for(workers,old_edges,1u<<20);
#pragma omp parallel for num_threads(threads) schedule(static) reduction(|:invalid)
  for(std::int64_t i=0;i<static_cast<std::int64_t>(retained.size());++i) {
    const auto run=retained[i],begin=old.edge_runs[run],end=old.edge_runs[run+1],target=out.edge_runs[i];
    const auto a=mapping[old.rows[begin]];
    for(auto j=begin;j<end;++j) {
      const auto d=mapping[old.cols[j]];
      invalid|=d<0;
      out.rows[target+j-begin]=a;out.cols[target+j-begin]=d;
    }
  }
  if(invalid){out.edge_runs.clear();return false;}
  std::copy(fresh.rows.begin(),fresh.rows.end(),out.rows.begin()+old_edges);
  std::copy(fresh.cols.begin(),fresh.cols.end(),out.cols.begin()+old_edges);
  for(std::size_t i=1;i<fresh.runs.size();++i)out.edge_runs.push_back(old_edges+fresh.runs[i]);
  timing.edge_runs_retained=retained.size();
  timing.scratch_bytes_peak=std::max(timing.scratch_bytes_peak,retained.capacity()*sizeof(std::size_t));
  return true;
}

void derive_edge_runs(PersistentSurfaceSnapshot& out){
  out.edge_runs.clear();out.edge_runs.push_back(0);
  for(std::size_t i=1;i<out.rows.size();++i)if(out.rows[i]!=out.rows[i-1])out.edge_runs.push_back(i);
  if(!out.rows.empty())out.edge_runs.push_back(out.rows.size());
}

// A previous spanning forest is only a connectivity shortcut, never an
// authority for deleted edges. Seed the new forest with tree edges that
// provably survived the remap, connect fresh edges, then check every
// remaining edge. This reconstructs splits even inside a huge component.
void filter_components(PersistentSurfaceSnapshot& out,const PersistentSurfaceSnapshot* old,
                       const std::vector<std::int32_t>& mapping,const std::vector<Byte>& dirty,
                       std::size_t retained_edges,bool reuse_state,PersistentGraphTiming& timing){
  const auto n=out.size();std::vector<std::int32_t> parent(n);
  std::iota(parent.begin(),parent.end(),std::int32_t{0});
  if(reuse_state) {
    out.forest_rows.reserve(n? n-1:0);
    out.forest_cols.reserve(n? n-1:0);
  }
  const auto root=[&](std::int32_t x){while(parent[x]!=x){parent[x]=parent[parent[x]];x=parent[x];}return x;};
  const auto unite=[&](std::int32_t a,std::int32_t b){
    auto r=root(a),s=root(b);
    if(r==s)return;
    parent[std::max(r,s)]=std::min(r,s);
    if(reuse_state){out.forest_rows.push_back(a);out.forest_cols.push_back(b);}
  };
  if(reuse_state&&old&&retained_edges) {
    for(std::size_t i=0;i<old->forest_rows.size();++i) {
      const auto a=mapping[old->forest_rows[i]],b=mapping[old->forest_cols[i]];
      if(a>=0&&b>=0&&!dirty[a]) {
        unite(a,b);++timing.component_forest_retained;
      }
    }
    timing.local_components=timing.component_forest_retained>0;
  }
  std::size_t visited=0;
  const auto visit=[&](std::size_t begin,std::size_t end){
    for(auto i=begin;i<end;++i) {
      const auto a=out.rows[i],b=out.cols[i];
      if(!reuse_state||parent[a]!=parent[b]){unite(a,b);++visited;}
    }
  };
  if(timing.local_components) {
    // Fresh edges often reconnect the surviving forest segments, making
    // most old edges cheap same-parent checks. Every edge is still checked.
    visit(retained_edges,out.rows.size());
    for(std::size_t i=0;i<n;++i)parent[i]=root(i);
    visit(0,retained_edges);
  } else visit(0,out.rows.size());
  timing.component_edges_visited=visited;
  std::vector<std::uint32_t> counts(n,0);
  for(std::size_t i=0;i<n;++i){parent[i]=root(i);++counts[parent[i]];}
  std::vector<std::int32_t> labels(n,-1);std::int32_t next=0;
  for(std::size_t i=0;i<n;++i)if(counts[i]>=static_cast<std::uint32_t>(out.options.min_region_voxels))labels[i]=next++;
  out.components.resize(n);for(std::size_t i=0;i<n;++i)out.components[i]=labels[parent[i]];
  timing.scratch_bytes_peak=std::max(timing.scratch_bytes_peak,
    parent.capacity()*sizeof(std::int32_t)+counts.capacity()*sizeof(std::uint32_t)+labels.capacity()*sizeof(std::int32_t));
}
}  // namespace

std::size_t PersistentSurfaceSnapshot::storage_bytes() const {
  return points.capacity()*sizeof(double)+normals.capacity()*sizeof(double)+size()*sizeof(bool)+
    (rows.capacity()+cols.capacity()+components.capacity()+forest_rows.capacity()+forest_cols.capacity())*sizeof(std::int32_t)+
    edge_runs.capacity()*sizeof(std::size_t)+(grid?grid->storage_bytes():0);
}

namespace {
PersistentSurfaceUpdate update_surface_impl(const std::shared_ptr<PersistentSurfaceSnapshot>& previous,
  const double* points,std::size_t n,const std::int64_t* old_index,const std::int64_t* new_index,
  std::size_t matches,const SurfaceOptions& options,double max_dirty_fraction,bool reuse_state,
  std::vector<double>* owned_points,PersistentGraphExecution execution){
  const auto begin=Clock::now();validate_options(options);
  const double radius=std::max(options.normal_radius,options.neighbor_radius);
  // Shared grid cell size is set by the largest radius, as in the
  // stateless fused graph; do not narrow valid full-rebuild coordinates.
  validate_points(points,n,radius);
  if(!std::isfinite(max_dirty_fraction)||max_dirty_fraction<0||max_dirty_fraction>1)throw std::invalid_argument("invalid dirty fraction");
  validate_matches(old_index,new_index,matches,previous?previous->size():0,n);
  PersistentSurfaceUpdate result;
  auto& timing=result.timing;const auto changed_start=Clock::now();
  bool full=!previous||!previous->size()||!n||!same_options(previous->options,options);
  std::vector<Byte> changed(n,1),normal_dirty,edge_dirty;std::vector<std::int32_t> old_to_new;
  std::vector<double> seeds;
  if(!full){
    old_to_new.assign(previous->size(),-1);
    for(std::size_t i=0;i<matches;++i){const auto a=old_index[i],b=new_index[i];
      const auto* old=previous->points.data()+3*a;const auto* p=points+3*b;
      if(old[0]==p[0]&&old[1]==p[1]&&old[2]==p[2]){changed[b]=0;old_to_new[a]=static_cast<std::int32_t>(b);}}
    const auto changed_count=count_set(changed);
    if(!changed_count&&matches==n&&n==previous->size()&&std::memcmp(points,previous->points.data(),3*n*sizeof(double))==0){
      // Same sorted cell order, measured geometry and graph options. All
      // graph arrays can remain owned by the previous immutable snapshot.
      result.snapshot=previous;result.incremental=true;timing.retained_bytes=previous->storage_bytes();timing.wall_ms=ms(Clock::now()-begin);return result;}
    if(static_cast<double>(changed_count)/n>max_dirty_fraction)full=true;
    else{
      for(std::size_t i=0;i<n;++i)if(changed[i])seeds.insert(seeds.end(),points+3*i,points+3*i+3);
      for(std::size_t i=0;i<previous->size();++i)if(old_to_new[i]<0)seeds.insert(seeds.end(),previous->points.data()+3*i,previous->points.data()+3*i+3);
    }
  }
  timing.changes_ms=ms(Clock::now()-changed_start);
  auto snapshot=std::make_shared<PersistentSurfaceSnapshot>();snapshot->options=options;
  if(owned_points)snapshot->points=std::move(*owned_points);
  else if(n)snapshot->points.assign(points,points+3*n);
  points=snapshot->points.data();
  snapshot->normals.resize(3*n);snapshot->reliable=std::make_unique<bool[]>(n);
  if(!n){result.snapshot=std::move(snapshot);timing.wall_ms=ms(Clock::now()-begin);return result;}
  auto* accelerator=execution.accelerator;
  if(accelerator&&!accelerator->supports(n,options))accelerator=nullptr;
  const bool gpu_halo=accelerator&&accelerator->accelerates_halo();
  std::unique_lock<std::mutex> lease;
  if(accelerator){lease=std::unique_lock<std::mutex>(accelerator->transaction_mutex());timing.used_gpu=true;}
  const auto grid_start=Clock::now();
  std::shared_ptr<Grid> grid_owner;
  if(reuse_state&&!full&&previous->grid) {
    grid_owner=std::make_shared<Grid>(points,n,radius,*previous->grid,old_to_new,!gpu_halo);
    timing.grid_retained=n-count_set(changed);
  } else grid_owner=std::make_shared<Grid>(points,n,radius,true,!gpu_halo);
  const auto& grid=*grid_owner;
  if(reuse_state)snapshot->grid=grid_owner;
  timing.grid_ms=ms(Clock::now()-grid_start);
  if(accelerator)accelerator->prepare(*snapshot,grid,timing);
  const auto halo=[&](double halo_radius,std::vector<Byte>& dirty){
    if(gpu_halo)accelerator->mark_halo(seeds,halo_radius,dirty,timing);
    else mark_halo(grid,seeds,radius,halo_radius,dirty,options.workers);
  };
  if(!full){
    normal_dirty=changed;auto start=Clock::now();halo(options.normal_radius,normal_dirty);
    timing.normal_halo_ms=ms(Clock::now()-start);timing.normal_dirty=count_set(normal_dirty);
    if(static_cast<double>(timing.normal_dirty)/n>max_dirty_fraction)full=true;
    else{edge_dirty=normal_dirty;for(std::size_t i=0;i<n;++i)if(normal_dirty[i]&&(!reuse_state||!changed[i]))seeds.insert(seeds.end(),points+3*i,points+3*i+3);
      start=Clock::now();halo(options.neighbor_radius,edge_dirty);
      timing.edge_halo_ms=ms(Clock::now()-start);timing.edge_dirty=count_set(edge_dirty);
      if(static_cast<double>(timing.edge_dirty)/n>max_dirty_fraction)full=true;}
  }
  if(full){normal_dirty.assign(n,1);edge_dirty.assign(n,1);timing.normal_dirty=timing.edge_dirty=n;}
  else{
    for(std::size_t a=0;a<old_to_new.size();++a)if(old_to_new[a]>=0){const auto b=old_to_new[a];
      std::copy_n(previous->normals.data()+3*a,3,snapshot->normals.data()+3*b);snapshot->reliable[b]=previous->reliable[a];}
  }
  auto fresh=accelerator?accelerator->recalculate(*snapshot,normal_dirty,edge_dirty,timing):
    recalculate(*snapshot,grid,normal_dirty,edge_dirty,timing,execution.compact_edges);
  const auto fresh_count=fresh.rows.size();
  const auto remap_start=Clock::now();
  if(full){
    snapshot->rows=std::move(fresh.rows);snapshot->cols=std::move(fresh.cols);
    if(execution.compact_edges)snapshot->edge_runs=std::move(fresh.runs);
  } else if(!execution.compact_edges||!remap_edge_runs(*snapshot,*previous,old_to_new,edge_dirty,fresh,options.workers,timing)) {
    remap_edges(*snapshot,*previous,old_to_new,edge_dirty,std::move(fresh),options.workers);
  }
  if(execution.compact_edges&&snapshot->edge_runs.empty())derive_edge_runs(*snapshot);
  timing.remap_ms=ms(Clock::now()-remap_start);
  const auto component_start=Clock::now();
  filter_components(*snapshot,full?nullptr:previous.get(),old_to_new,edge_dirty,snapshot->rows.size()-fresh_count,reuse_state,timing);
  timing.components_ms=ms(Clock::now()-component_start);
  if(reuse_state&&!gpu_halo)grid_owner->release_query_storage();
  timing.retained_bytes=snapshot->storage_bytes();
  result.snapshot=std::move(snapshot);result.incremental=!full;result.dirty_voxels=full?n:timing.edge_dirty;timing.wall_ms=ms(Clock::now()-begin);return result;
}

}  // namespace

PersistentSurfaceUpdate update_persistent_surface(const std::shared_ptr<PersistentSurfaceSnapshot>& previous,
  const double* points,std::size_t n,const std::int64_t* old_index,const std::int64_t* new_index,
  std::size_t matches,const SurfaceOptions& options,double max_dirty_fraction,bool reuse_state,PersistentGraphExecution execution) {
  return update_surface_impl(previous,points,n,old_index,new_index,matches,options,max_dirty_fraction,reuse_state,nullptr,execution);
}
PersistentSurfaceUpdate update_persistent_surface_owned(const std::shared_ptr<PersistentSurfaceSnapshot>& previous,
  std::vector<double>&& points,const std::int64_t* old_index,const std::int64_t* new_index,
  std::size_t matches,const SurfaceOptions& options,double max_dirty_fraction,bool reuse_state,PersistentGraphExecution execution) {
  if(points.size()%3)throw std::invalid_argument("expected Nx3 owned points");
  return update_surface_impl(previous,points.data(),points.size()/3,old_index,new_index,matches,options,max_dirty_fraction,reuse_state,&points,execution);
}

StableRegions assign_stable_regions(const std::int32_t* components,const std::int32_t* old_regions,
                                    std::size_t n,std::int64_t next_region){
  if((n&&(!components||!old_regions))||next_region<0||next_region>std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("invalid stable region input");
  StableRegions result;result.regions.assign(n,-1);result.next_region=next_region;
  std::int32_t max_component=-1;
  using Pair=std::pair<std::int32_t,std::int32_t>;std::vector<Pair> pairs;
  for(std::size_t i=0;i<n;++i){const auto c=components[i],r=old_regions[i];if(c>=0){if(static_cast<std::uint64_t>(c)>=n)throw std::invalid_argument("component out of range");
      max_component=std::max(c,max_component);if(r>=0)pairs.emplace_back(c,r);}}
  if(max_component<0)return result;
  std::sort(pairs.begin(),pairs.end());struct Overlap{Pair pair;std::size_t count;};std::vector<Overlap> overlaps;
  for(std::size_t i=0;i<pairs.size();){auto j=i+1;while(j<pairs.size()&&pairs[j]==pairs[i])++j;overlaps.push_back({pairs[i],j-i});i=j;}
  std::stable_sort(overlaps.begin(),overlaps.end(),[](const auto& a,const auto& b){return a.count>b.count;});
  std::vector<std::int32_t> mapping(static_cast<std::size_t>(max_component)+1,-1);std::unordered_set<std::int32_t> used;
  for(const auto& o:overlaps){const auto c=o.pair.first,r=o.pair.second;if(mapping[c]<0&&used.insert(r).second)mapping[c]=r;}
  std::vector<Byte> present(mapping.size(),0);for(std::size_t i=0;i<n;++i)if(components[i]>=0)present[components[i]]=1;
  for(std::size_t i=0;i<mapping.size();++i)if(present[i]&&mapping[i]<0){if(result.next_region>=std::numeric_limits<std::int32_t>::max())throw std::overflow_error("region ID space exhausted; start a new map");mapping[i]=static_cast<std::int32_t>(result.next_region++);}
  for(std::size_t i=0;i<n;++i)if(components[i]>=0)result.regions[i]=mapping[components[i]];
  return result;
}

VoxelMetadata remap_voxel_metadata(std::size_t n,std::size_t old_n,const std::int64_t* old_index,
  const std::int64_t* new_index,std::size_t matches,const std::int64_t* current_map,std::size_t current_count,
  const std::int64_t* captures,const std::int32_t* regions,const std::int32_t* semantic,
  const float* confidence,const double* label_stamp,std::int64_t capture_id,double stamp,double ttl){
  validate_matches(old_index,new_index,matches,old_n,n);
  if((old_n&&(!captures||!regions||!semantic||!confidence||!label_stamp))||(current_count&&!current_map)||
      !std::isfinite(stamp)||!std::isfinite(ttl)||ttl<0)throw std::invalid_argument("invalid voxel evidence metadata");
  for(std::size_t i=0;i<current_count;++i)if(current_map[i]<0||static_cast<std::uint64_t>(current_map[i])>=n)throw std::invalid_argument("current voxel index out of range");
  VoxelMetadata out;out.captures.assign(n,-1);out.old_regions.assign(n,-1);out.semantic.assign(n,0);out.confidence.assign(n,0);
  out.label_stamp.assign(n,-std::numeric_limits<double>::infinity());
  for(std::size_t i=0;i<matches;++i){const auto a=old_index[i],b=new_index[i];out.captures[b]=captures[a];out.old_regions[b]=regions[a];
    out.label_stamp[b]=label_stamp[a];if(!(ttl>0&&stamp>label_stamp[a]+ttl)){out.semantic[b]=semantic[a];out.confidence[b]=confidence[a];}}
  for(std::size_t i=0;i<current_count;++i)out.captures[current_map[i]]=capture_id;
  return out;
}
}  // namespace supermap_kernels
