#include "supermap_kernels/cuda_surface_graph.hpp"
#include "spatial_grid.hpp"
#include "surface_math.hpp"
#include "cuda_workspace.hpp"
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>

namespace supermap_kernels {
using namespace cuda_detail;
namespace {
constexpr int max_k=32;
struct Range {std::uint32_t begin,end;};
struct SurfaceGroup {std::int64_t x,y,z;std::uint32_t begin,end;};

__device__ bool group_before(const SurfaceGroup& a,std::int64_t x,std::int64_t y,std::int64_t z) {
  return a.x!=x?a.x<x:a.y!=y?a.y<y:a.z<z;
}
// Lookup each occupied cell's 27 sparse candidate ranges once on-device.
// This replaces the original serial host-side hash lookup for every group.
__global__ void build_group_ranges(const SurfaceGroup* groups,std::size_t count,Range* ranges) {
  for(std::size_t g=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;g<count;g+=static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    const auto a=groups[g];unsigned slot=0;
    for(std::int64_t dx=-1;dx<=1;++dx)for(std::int64_t dy=-1;dy<=1;++dy)for(std::int64_t dz=-1;dz<=1;++dz) {
      const auto x=a.x+dx,y=a.y+dy,z=a.z+dz;std::size_t lo=0,hi=count;
      while(lo<hi){const auto mid=lo+(hi-lo)/2;if(group_before(groups[mid],x,y,z))lo=mid+1;else hi=mid;}
      Range r{};if(lo<count&&groups[lo].x==x&&groups[lo].y==y&&groups[lo].z==z)r={groups[lo].begin,groups[lo].end};
      ranges[g*27+slot++]=r;
    }
  }
}
struct Edge {std::int32_t row,col;};

__device__ bool before(double a,int ai,double b,int bi) {
  return a<b || (a==b && ai<bi);
}
__device__ void swap_pair(double* d,int* idx,int a,int b) {
  double x=d[a];d[a]=d[b];d[b]=x;int j=idx[a];idx[a]=idx[b];idx[b]=j;
}
__device__ void sift_down(double* d,int* idx,int n,int parent) {
  for (;;) {
    int child=2*parent+1;
    if (child>=n) break;
    if (child+1<n && before(d[child],idx[child],d[child+1],idx[child+1])) ++child;
    if (!before(d[parent],idx[parent],d[child],idx[child])) break;
    swap_pair(d,idx,parent,child);parent=child;
  }
}

// One query owns its bounded max heap. Equal distances are ordered by
// original point index exactly as the native CPU graph. No FP32 narrowing.
__global__ void find_neighbors(const double* xyz,std::size_t n,const std::int32_t* query,
                                const std::int32_t* sorted,const std::uint32_t* group_of,
                                const Range* ranges,int k,double radius2,double normal2,double edge2,
                                std::int32_t* lists,std::uint32_t* normal_counts,std::uint32_t* edge_counts) {
  for (std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    double distances[max_k];int indices[max_k];int count=0;
    const auto a=query?static_cast<std::size_t>(query[i]):i;
    const auto group=group_of[a];const double* q=xyz+3*a;
    for (std::size_t g=static_cast<std::size_t>(group)*27;g<static_cast<std::size_t>(group)*27+27;++g) {
      const auto range=ranges[g];
      for (auto j=range.begin;j<range.end;++j) {
        const auto candidate=sorted[j];
        const double d2=detail::squared_distance(xyz+3*static_cast<std::size_t>(candidate),q);
        if (!(d2<radius2)) continue;
        if (count<k) {
          int child=count++;distances[child]=d2;indices[child]=candidate;
          while (child>0) {
            const int parent=(child-1)/2;
            if (!before(distances[parent],indices[parent],distances[child],indices[child])) break;
            swap_pair(distances,indices,parent,child);child=parent;
          }
        } else if (before(d2,candidate,distances[0],indices[0])) {
          distances[0]=d2;indices[0]=candidate;sift_down(distances,indices,count,0);
        }
      }
    }
    for (int end=count-1;end>0;--end) {swap_pair(distances,indices,0,end);sift_down(distances,indices,end,0);}
    std::uint32_t nc=0,ec=0;
    for (int j=0;j<count;++j) {
      lists[i*k+j]=indices[j];nc+=distances[j]<normal2;ec+=distances[j]<edge2;
    }
    normal_counts[i]=nc;edge_counts[i]=ec;
  }
}

struct NeighborAt {
  const std::int32_t* list;
  __host__ __device__ std::int64_t operator()(std::size_t j) const {return list[j];}
};
__global__ void calculate_normals(const double* xyz,std::size_t n,int k,const std::int32_t* query,
                                  const std::uint8_t* normal_dirty,const std::int32_t* lists,
                                  const std::uint32_t* counts,double* normals,bool* reliable) {
  for (std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    if(normal_dirty&&!normal_dirty[i])continue;
    const auto a=query?static_cast<std::size_t>(query[i]):i;
    detail::normal_from(xyz,counts[i],NeighborAt{lists+i*k},normals+3*a,reliable+a);
  }
}
__global__ void calculate_edges(const double* xyz,std::size_t n,int k,const std::int32_t* query,const std::int32_t* lists,
                                const std::uint32_t* prefixes,const double* normals,const bool* reliable,
                                double cosine,double tolerance,std::int32_t* kept,std::uint32_t* counts) {
  for (std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    const auto a=query?static_cast<std::size_t>(query[i]):i;
    std::uint32_t count=0;
    for (std::uint32_t j=0;j<prefixes[i];++j) {
      const auto b=lists[i*k+j];
      if (b!=static_cast<std::int32_t>(a) && detail::keep_edge(xyz,normals,reliable,a,b,cosine,tolerance))
        kept[i*k+count++]=b;
    }
    counts[i]=count;
  }
  if (!blockIdx.x && !threadIdx.x) counts[n]=0;
}
__global__ void compact_edges(std::size_t n,int k,const std::int32_t* kept,const std::uint32_t* counts,
                              const std::uint32_t* offsets,Edge* edges) {
  for (std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    for (std::uint32_t j=0;j<counts[i];++j) edges[offsets[i]+j]={static_cast<std::int32_t>(i),kept[i*k+j]};
  }
}

struct GridTransfer {
  std::vector<std::int32_t> indices;
  std::vector<std::uint32_t> point_group;
  std::vector<SurfaceGroup> groups;
};
void fill_grid_transfer(const detail::Grid& grid,std::size_t n,GridTransfer& result) {
  result.indices.assign(grid.indices().begin(),grid.indices().end());
  result.point_group.resize(n);result.groups.clear();result.groups.reserve(grid.groups().size());
  for(std::size_t g=0;g<grid.groups().size();++g) {
    const auto& a=grid.groups()[g];result.groups.push_back({a.cell.x,a.cell.y,a.cell.z,static_cast<std::uint32_t>(a.begin),static_cast<std::uint32_t>(a.end)});
    for(auto i=a.begin;i<a.end;++i)result.point_group[grid.point_index(i)]=static_cast<std::uint32_t>(g);
  }
}
GridTransfer grid_transfer(const double* xyz,std::size_t n,double radius) {
  detail::Grid grid(xyz,static_cast<std::int64_t>(n),radius,true,false);
  GridTransfer result;fill_grid_transfer(grid,n,result);return result;
}

// A seed query traverses only sparse occupied current-cell ranges. Atomic
// OR makes overlapping seeds deterministic; the bitset is initialized from
// the CPU's changed/normal-dirty flags before each halo.
__global__ void mark_seed_halo(const double* xyz,const double* seeds,std::size_t count,
                               const std::int32_t* sorted,const SurfaceGroup* groups,std::size_t group_count,
                               double cell_size,double radius2,std::uint32_t* dirty) {
  for(std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<count;
      i+=static_cast<std::size_t>(blockDim.x)*gridDim.x) {
    const auto* q=seeds+3*i;
    const auto x=static_cast<std::int64_t>(floor(q[0]/cell_size));
    const auto y=static_cast<std::int64_t>(floor(q[1]/cell_size));
    const auto z=static_cast<std::int64_t>(floor(q[2]/cell_size));
    for(std::int64_t dx=-1;dx<=1;++dx)for(std::int64_t dy=-1;dy<=1;++dy)for(std::int64_t dz=-1;dz<=1;++dz) {
      const auto a=x+dx,b=y+dy,c=z+dz;std::size_t lo=0,hi=group_count;
      while(lo<hi){const auto mid=lo+(hi-lo)/2;if(group_before(groups[mid],a,b,c))lo=mid+1;else hi=mid;}
      if(lo==group_count||groups[lo].x!=a||groups[lo].y!=b||groups[lo].z!=c)continue;
      const auto group=groups[lo];
      for(auto j=group.begin;j<group.end;++j) {
        const auto index=sorted[j];
        if(detail::squared_distance(xyz+3*static_cast<std::size_t>(index),q)<radius2)
          atomicOr(dirty+(index>>5),1u<<(index&31));
      }
    }
  }
}
__global__ void compact_columns(std::size_t n,int k,const std::int32_t* lists,const std::uint32_t* counts,
                                const std::uint32_t* offsets,std::int32_t* cols) {
  for(std::size_t i=blockIdx.x*static_cast<std::size_t>(blockDim.x)+threadIdx.x;i<n;i+=static_cast<std::size_t>(blockDim.x)*gridDim.x)
    for(std::uint32_t j=0;j<counts[i];++j)cols[offsets[i]+j]=lists[i*k+j];
}
unsigned blocks_for(std::size_t n){return static_cast<unsigned>(std::min<std::size_t>((n-1)/256+1,65535));}
using Clock=std::chrono::steady_clock;
double ms(Clock::duration duration){return std::chrono::duration<double,std::milli>(duration).count();}
double elapsed(cudaEvent_t a,cudaEvent_t b){float t=0;check(cudaEventElapsedTime(&t,a,b),"measure surface phase");return t;}

}  // namespace

struct CudaSurfaceWorkspace::Impl {
  explicit Impl(int chosen):device(chosen) {
    DeviceGuard guard(device);
    try {check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create surface stream");
      for(auto& e:events)check(cudaEventCreate(&e),"create surface timing event");}
    catch(...) {for(auto e:events)if(e)cudaEventDestroy(e);if(stream)cudaStreamDestroy(stream);throw;}
  }
  ~Impl(){int previous;if(cudaGetDevice(&previous)!=cudaSuccess||cudaSetDevice(device)!=cudaSuccess)return;
    if(stream)cudaStreamSynchronize(stream);
    xyz.release();sorted.release();groups.release();grid_groups.release();ranges.release();lists.release();normal_counts.release();edge_prefix.release();
    normals.release();reliable.release();kept.release();edge_counts.release();edge_offsets.release();edges.release();scratch.release();
    host_total.release();host_normals.release();host_reliable.release();host_edges.release();
    for(auto e:events)if(e)cudaEventDestroy(e);if(stream)cudaStreamDestroy(stream);cudaSetDevice(previous);}
  std::size_t bytes() const {return (xyz.capacity+normals.capacity)*sizeof(double)+(sorted.capacity+lists.capacity+kept.capacity)*sizeof(std::int32_t)+
    (groups.capacity+normal_counts.capacity+edge_prefix.capacity+edge_counts.capacity+edge_offsets.capacity)*sizeof(std::uint32_t)+
    grid_groups.capacity*sizeof(SurfaceGroup)+
    ranges.capacity*sizeof(Range)+reliable.capacity*sizeof(bool)+edges.capacity*sizeof(Edge)+scratch.capacity;}
  int device;cudaStream_t stream=nullptr;cudaEvent_t events[10]={};
  DeviceBuffer<double> xyz,normals;
  DeviceBuffer<std::int32_t> sorted,lists,kept;
  DeviceBuffer<std::uint32_t> groups,normal_counts,edge_prefix,edge_counts,edge_offsets;
  DeviceBuffer<SurfaceGroup> grid_groups;
  DeviceBuffer<Range> ranges;DeviceBuffer<bool> reliable;DeviceBuffer<Edge> edges;DeviceBuffer<std::uint8_t> scratch;
  PinnedBuffer<std::uint32_t> host_total;PinnedBuffer<double> host_normals;PinnedBuffer<bool> host_reliable;PinnedBuffer<Edge> host_edges;
  mutable std::mutex mutex;SurfaceTiming timing;
};
CudaSurfaceWorkspace::CudaSurfaceWorkspace(int device){int count=0;check(cudaGetDeviceCount(&count),"enumerate CUDA devices");
  if(device<0||device>=count)throw std::invalid_argument("CUDA surface device unavailable");impl_=std::make_unique<Impl>(device);}
CudaSurfaceWorkspace::~CudaSurfaceWorkspace()=default;

CudaSurfaceGraph CudaSurfaceWorkspace::graph(const double* xyz,std::size_t n,double normal_radius,double neighbor_radius,
                                              int max_neighbors,double cosine,double tolerance) {
  const auto start=Clock::now();
  if ((n&&!xyz)||max_neighbors<1||max_neighbors>max_k||n>static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())/max_k||
      !(normal_radius>0)||!(neighbor_radius>0)||!std::isfinite(normal_radius)||!std::isfinite(neighbor_radius)||
      !std::isfinite(cosine)||!std::isfinite(tolerance)||cosine<0||cosine>1||tolerance<0)throw std::invalid_argument("invalid CUDA surface graph input");
  const double radius=std::max(normal_radius,neighbor_radius);
  for(std::size_t i=0;i<3*n;++i)if(!(std::abs(xyz[i])<1e18*radius))throw std::invalid_argument("surface points must be finite and within grid range");
  std::lock_guard<std::mutex> lock(impl_->mutex);auto& p=*impl_;p.timing={};CudaSurfaceGraph result;
  if(!n){p.timing.device_capacity_bytes=p.bytes();return result;}
  const auto grid_start=Clock::now();const auto grid=grid_transfer(xyz,n,radius);p.timing.grid_ms=ms(Clock::now()-grid_start);
  const int k=std::min<int>(static_cast<int>(n),max_neighbors);
  DeviceGuard guard(p.device);
  p.xyz.ensure(3*n);p.sorted.ensure(n);p.groups.ensure(n);p.grid_groups.ensure(grid.groups.size());p.ranges.ensure(grid.groups.size()*27);
  p.lists.ensure(n*k);p.normal_counts.ensure(n);p.edge_prefix.ensure(n);p.normals.ensure(3*n);p.reliable.ensure(n);
  p.kept.ensure(n*k);p.edge_counts.ensure(n+1);p.edge_offsets.ensure(n+1);p.edges.ensure(n*k);
  p.host_total.ensure(1);p.host_normals.ensure(3*n);p.host_reliable.ensure(n);
  std::size_t scratch=0;check(cub::DeviceScan::ExclusiveSum(nullptr,scratch,p.edge_counts.data,p.edge_offsets.data,static_cast<int>(n+1),p.stream),"size edge scan scratch");
  p.scratch.ensure(std::max<std::size_t>(scratch,1));
  const unsigned blocks=static_cast<unsigned>(std::min<std::size_t>((n-1)/256+1,65535));
  try {
    const auto record=[&](int i){check(cudaEventRecord(p.events[i],p.stream),"record surface phase");};
    const auto upload=[&](auto* dst,const auto* src,std::size_t count){if(count)check(cudaMemcpyAsync(dst,src,count*sizeof(*dst),cudaMemcpyHostToDevice,p.stream),"upload surface input");};
    record(0);upload(p.xyz.data,xyz,3*n);upload(p.sorted.data,grid.indices.data(),n);upload(p.groups.data,grid.point_group.data(),n);
    upload(p.grid_groups.data,grid.groups.data(),grid.groups.size());record(1);
    const unsigned group_blocks=static_cast<unsigned>(std::min<std::size_t>((grid.groups.size()-1)/256+1,65535));
    build_group_ranges<<<group_blocks,256,0,p.stream>>>(p.grid_groups.data,grid.groups.size(),p.ranges.data);
    check(cudaGetLastError(),"launch sparse group neighborhoods");record(2);
    find_neighbors<<<blocks,256,0,p.stream>>>(p.xyz.data,n,nullptr,p.sorted.data,p.groups.data,p.ranges.data,k,
        radius*radius,normal_radius*normal_radius,neighbor_radius*neighbor_radius,p.lists.data,p.normal_counts.data,p.edge_prefix.data);
    check(cudaGetLastError(),"launch deterministic nearest lists");record(3);
    calculate_normals<<<blocks,256,0,p.stream>>>(p.xyz.data,n,k,nullptr,nullptr,p.lists.data,p.normal_counts.data,p.normals.data,p.reliable.data);
    check(cudaGetLastError(),"launch surface normals");record(4);
    calculate_edges<<<blocks,256,0,p.stream>>>(p.xyz.data,n,k,nullptr,p.lists.data,p.edge_prefix.data,p.normals.data,p.reliable.data,cosine,tolerance,p.kept.data,p.edge_counts.data);
    check(cudaGetLastError(),"launch surface edges");record(5);
    check(cub::DeviceScan::ExclusiveSum(p.scratch.data,scratch,p.edge_counts.data,p.edge_offsets.data,static_cast<int>(n+1),p.stream),"scan edge counts");
    compact_edges<<<blocks,256,0,p.stream>>>(n,k,p.kept.data,p.edge_counts.data,p.edge_offsets.data,p.edges.data);
    check(cudaGetLastError(),"launch ordered edge compaction");record(6);
    check(cudaMemcpyAsync(p.host_total.data,p.edge_offsets.data+n,sizeof(std::uint32_t),cudaMemcpyDeviceToHost,p.stream),"read compact edge count");record(7);
    check(cudaStreamSynchronize(p.stream),"wait for edge count");const auto edges=p.host_total.data[0];
    if(edges>n*static_cast<std::size_t>(k))throw std::runtime_error("invalid compact edge count");
    p.host_edges.ensure(edges);record(8);
    check(cudaMemcpyAsync(p.host_normals.data,p.normals.data,3*n*sizeof(double),cudaMemcpyDeviceToHost,p.stream),"download normals");
    check(cudaMemcpyAsync(p.host_reliable.data,p.reliable.data,n*sizeof(bool),cudaMemcpyDeviceToHost,p.stream),"download planarity");
    if(edges)check(cudaMemcpyAsync(p.host_edges.data,p.edges.data,edges*sizeof(Edge),cudaMemcpyDeviceToHost,p.stream),"download compact graph");record(9);
    check(cudaStreamSynchronize(p.stream),"wait for surface graph");
    const auto unpack=Clock::now();result.normals.assign(p.host_normals.data,p.host_normals.data+3*n);
    result.reliable.resize(n);for(std::size_t i=0;i<n;++i)result.reliable[i]=p.host_reliable.data[i];
    result.rows.resize(edges);result.cols.resize(edges);for(std::size_t i=0;i<edges;++i){result.rows[i]=p.host_edges.data[i].row;result.cols[i]=p.host_edges.data[i].col;}
    p.timing.unpack_ms=ms(Clock::now()-unpack);p.timing.upload_ms=elapsed(p.events[0],p.events[1]);p.timing.group_neighbors_ms=elapsed(p.events[1],p.events[2]);p.timing.neighbors_ms=elapsed(p.events[2],p.events[3]);
    p.timing.normals_ms=elapsed(p.events[3],p.events[4]);p.timing.edges_ms=elapsed(p.events[4],p.events[5]);p.timing.compact_ms=elapsed(p.events[5],p.events[6]);
    p.timing.count_readback_ms=elapsed(p.events[6],p.events[7]);p.timing.download_ms=elapsed(p.events[8],p.events[9]);
    p.timing.upload_bytes=3*n*sizeof(double)+n*(sizeof(std::int32_t)+sizeof(std::uint32_t))+grid.groups.size()*sizeof(SurfaceGroup);
    p.timing.download_bytes=3*n*sizeof(double)+n*sizeof(bool)+edges*sizeof(Edge)+sizeof(std::uint32_t);p.timing.device_capacity_bytes=p.bytes();p.timing.wall_ms=ms(Clock::now()-start);
  }catch(...){cudaStreamSynchronize(p.stream);throw;}
  return result;
}
SurfaceTiming CudaSurfaceWorkspace::last_timing()const{std::lock_guard<std::mutex> lock(impl_->mutex);return impl_->timing;}
struct CudaPersistentWorkspace::Impl {
  explicit Impl(int chosen,bool halo):device(chosen),gpu_halo(halo) {
    DeviceGuard guard(device);
    try {
      check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create persistent surface stream");
      for(auto& e:events)check(cudaEventCreate(&e),"create persistent timing event");
    } catch(...) {
      for(auto e:events)if(e)cudaEventDestroy(e);
      if(stream)cudaStreamDestroy(stream);
      throw;
    }
  }
  ~Impl() {
    int previous;
    if(cudaGetDevice(&previous)!=cudaSuccess||cudaSetDevice(device)!=cudaSuccess)return;
    if(stream)cudaStreamSynchronize(stream);
    xyz.release();seeds.release();normals.release();sorted.release();query.release();lists.release();cols.release();
    groups.release();dirty.release();normal_counts.release();edge_prefix.release();edge_counts.release();offsets.release();
    grid_groups.release();ranges.release();reliable.release();normal_query.release();scratch.release();
    host_dirty.release();host_offsets.release();host_normals.release();host_reliable.release();host_cols.release();
    for(auto e:events)if(e)cudaEventDestroy(e);
    if(stream)cudaStreamDestroy(stream);
    cudaSetDevice(previous);
  }
  void record(int i){check(cudaEventRecord(events[i],stream),"record persistent surface phase");}
  template<class T>void upload(T* dst,const T* src,std::size_t n,PersistentGraphTiming& timing) {
    if(n)check(cudaMemcpyAsync(dst,src,n*sizeof(T),cudaMemcpyHostToDevice,stream),"upload persistent surface input");
    timing.gpu_upload_bytes+=n*sizeof(T);
  }
  template<class T>void download(T* dst,const T* src,std::size_t n,PersistentGraphTiming& timing) {
    if(n)check(cudaMemcpyAsync(dst,src,n*sizeof(T),cudaMemcpyDeviceToHost,stream),"download persistent surface result");
    timing.gpu_download_bytes+=n*sizeof(T);
  }
  void capacities(PersistentGraphTiming& t)const {
    t.gpu_device_capacity_bytes=(xyz.capacity+seeds.capacity+normals.capacity)*sizeof(double)+
      (sorted.capacity+query.capacity+lists.capacity+cols.capacity)*sizeof(std::int32_t)+
      (groups.capacity+dirty.capacity+normal_counts.capacity+edge_prefix.capacity+edge_counts.capacity+offsets.capacity)*sizeof(std::uint32_t)+
      grid_groups.capacity*sizeof(SurfaceGroup)+ranges.capacity*sizeof(Range)+
      reliable.capacity*sizeof(bool)+normal_query.capacity+scratch.capacity;
    t.gpu_pinned_capacity_bytes=(host_dirty.capacity+host_offsets.capacity)*sizeof(std::uint32_t)+
      host_normals.capacity*sizeof(double)+host_reliable.capacity*sizeof(bool)+host_cols.capacity*sizeof(std::int32_t);
  }
  int device;bool gpu_halo;std::size_t n=0;double cell_size=0;
  cudaStream_t stream=nullptr;cudaEvent_t events[10]={};
  DeviceBuffer<double> xyz,seeds,normals;
  DeviceBuffer<std::int32_t> sorted,query,lists,cols;
  DeviceBuffer<std::uint32_t> groups,dirty,normal_counts,edge_prefix,edge_counts,offsets;
  DeviceBuffer<SurfaceGroup> grid_groups;
  DeviceBuffer<Range> ranges;
  DeviceBuffer<bool> reliable;
  DeviceBuffer<std::uint8_t> normal_query,scratch;
  PinnedBuffer<std::uint32_t> host_dirty,host_offsets;
  PinnedBuffer<double> host_normals;PinnedBuffer<bool> host_reliable;
  PinnedBuffer<std::int32_t> host_cols;
  GridTransfer grid;
  std::vector<std::int32_t> queries;
  std::vector<std::uint8_t> normal_flags;
};
CudaPersistentWorkspace::CudaPersistentWorkspace(int device,bool gpu_halo) {
  int count=0;check(cudaGetDeviceCount(&count),"enumerate CUDA devices");
  if(device<0||device>=count)throw std::invalid_argument("persistent CUDA device unavailable");
  impl_=std::make_unique<Impl>(device,gpu_halo);
}
CudaPersistentWorkspace::~CudaPersistentWorkspace()=default;
bool CudaPersistentWorkspace::supports(std::size_t n,const SurfaceOptions& opts)const {
  return opts.max_neighbors<=max_k&&n<=static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())/max_k;
}
bool CudaPersistentWorkspace::accelerates_halo()const{return impl_->gpu_halo;}

void CudaPersistentWorkspace::prepare(const PersistentSurfaceSnapshot& out,const detail::Grid& grid,PersistentGraphTiming& timing){
  const auto start=Clock::now();auto& p=*impl_;DeviceGuard guard(p.device);
  p.n=out.size();p.cell_size=std::max(out.options.normal_radius,out.options.neighbor_radius)*(1.0+1e-6);
  fill_grid_transfer(grid,p.n,p.grid);
  p.xyz.ensure(3*p.n);p.sorted.ensure(p.n);p.groups.ensure(p.n);
  p.grid_groups.ensure(p.grid.groups.size());p.ranges.ensure(p.grid.groups.size()*27);
  try {
    p.record(0);p.upload(p.xyz.data,out.points.data(),3*p.n,timing);
    p.upload(p.sorted.data,p.grid.indices.data(),p.n,timing);
    p.upload(p.groups.data,p.grid.point_group.data(),p.n,timing);
    p.upload(p.grid_groups.data,p.grid.groups.data(),p.grid.groups.size(),timing);p.record(1);
    build_group_ranges<<<blocks_for(p.grid.groups.size()),256,0,p.stream>>>(
      p.grid_groups.data,p.grid.groups.size(),p.ranges.data);
    check(cudaGetLastError(),"launch persistent group neighborhoods");p.record(2);
    check(cudaStreamSynchronize(p.stream),"wait for persistent grid");
    timing.gpu_upload_ms+=elapsed(p.events[0],p.events[1]);
    timing.gpu_group_ms+=elapsed(p.events[1],p.events[2]);
    timing.gpu_prepare_ms=ms(Clock::now()-start);p.capacities(timing);
  }catch(...){cudaStreamSynchronize(p.stream);throw;}
}
void CudaPersistentWorkspace::mark_halo(const std::vector<double>& seeds,double radius,
                                        std::vector<std::uint8_t>& dirty,PersistentGraphTiming& timing) {
  if(seeds.empty())return;
  const auto start=Clock::now();auto& p=*impl_;DeviceGuard guard(p.device);
  const auto words=(p.n+31)/32,count=seeds.size()/3;
  p.seeds.ensure(seeds.size());p.dirty.ensure(words);p.host_dirty.ensure(words);
  std::fill_n(p.host_dirty.data,words,0u);
  for(std::size_t i=0;i<p.n;++i)if(dirty[i])p.host_dirty.data[i>>5]|=1u<<(i&31);
  try {
    p.record(0);p.upload(p.seeds.data,seeds.data(),seeds.size(),timing);
    p.upload(p.dirty.data,p.host_dirty.data,words,timing);p.record(1);
    mark_seed_halo<<<blocks_for(count),256,0,p.stream>>>(p.xyz.data,p.seeds.data,count,p.sorted.data,
      p.grid_groups.data,p.grid.groups.size(),p.cell_size,radius*radius,p.dirty.data);
    check(cudaGetLastError(),"launch sparse seed halo");p.record(2);
    p.download(p.host_dirty.data,p.dirty.data,words,timing);p.record(3);
    check(cudaStreamSynchronize(p.stream),"wait for persistent halo");
    for(std::size_t i=0;i<p.n;++i)dirty[i]=static_cast<std::uint8_t>((p.host_dirty.data[i>>5]>>(i&31))&1u);
    timing.gpu_upload_ms+=elapsed(p.events[0],p.events[1]);
    timing.gpu_download_ms+=elapsed(p.events[2],p.events[3]);
    timing.gpu_halo_ms+=ms(Clock::now()-start);p.capacities(timing);
  }catch(...){cudaStreamSynchronize(p.stream);throw;}
}
FreshSurfaceEdges CudaPersistentWorkspace::recalculate(PersistentSurfaceSnapshot& out,
    const std::vector<std::uint8_t>& normal_dirty,const std::vector<std::uint8_t>& edge_dirty,
    PersistentGraphTiming& timing) {
  const auto start=Clock::now();auto& p=*impl_;DeviceGuard guard(p.device);const auto& opts=out.options;
  p.queries.clear();p.normal_flags.clear();bool all_normals=true;
  for(std::size_t i=0;i<p.n;++i){
    all_normals=all_normals&&normal_dirty[i];
    if(edge_dirty[i]){p.queries.push_back(static_cast<std::int32_t>(i));p.normal_flags.push_back(normal_dirty[i]);}
  }
  FreshSurfaceEdges result;result.runs.push_back(0);const auto q=p.queries.size();
  if(!q){p.capacities(timing);return result;}
  const int k=std::min<int>(static_cast<int>(p.n),opts.max_neighbors);
  p.query.ensure(q);p.normal_query.ensure(q);p.lists.ensure(q*k);p.cols.ensure(q*k);
  p.normal_counts.ensure(q);p.edge_prefix.ensure(q);p.edge_counts.ensure(q+1);p.offsets.ensure(q+1);
  p.normals.ensure(3*p.n);p.reliable.ensure(p.n);p.host_offsets.ensure(q+1);
  p.host_normals.ensure(3*p.n);p.host_reliable.ensure(p.n);
  std::size_t scratch=0;
  check(cub::DeviceScan::ExclusiveSum(nullptr,scratch,p.edge_counts.data,p.offsets.data,static_cast<int>(q+1),p.stream),"size persistent edge scan");
  p.scratch.ensure(std::max<std::size_t>(scratch,1));
  try {
    p.record(0);p.upload(p.query.data,p.queries.data(),q,timing);
    p.upload(p.normal_query.data,p.normal_flags.data(),q,timing);
    if(!all_normals){
      p.upload(p.normals.data,out.normals.data(),3*p.n,timing);
      p.upload(p.reliable.data,out.reliable.get(),p.n,timing);
    }
    p.record(1);
    const auto blocks=blocks_for(q);
    const double radius=std::max(opts.normal_radius,opts.neighbor_radius);
    find_neighbors<<<blocks,256,0,p.stream>>>(p.xyz.data,q,p.query.data,p.sorted.data,p.groups.data,p.ranges.data,k,
      radius*radius,opts.normal_radius*opts.normal_radius,opts.neighbor_radius*opts.neighbor_radius,
      p.lists.data,p.normal_counts.data,p.edge_prefix.data);
    check(cudaGetLastError(),"launch persistent nearest lists");p.record(2);
    calculate_normals<<<blocks,256,0,p.stream>>>(p.xyz.data,q,k,p.query.data,p.normal_query.data,p.lists.data,
      p.normal_counts.data,p.normals.data,p.reliable.data);
    check(cudaGetLastError(),"launch persistent dirty normals");p.record(3);
    // The ordered nearest lists are no longer needed after normal estimation.
    // A query's forward-filtered edge list may overwrite its own prefix.
    calculate_edges<<<blocks,256,0,p.stream>>>(p.xyz.data,q,k,p.query.data,p.lists.data,p.edge_prefix.data,
      p.normals.data,p.reliable.data,opts.cosine,opts.plane_tolerance,p.lists.data,p.edge_counts.data);
    check(cudaGetLastError(),"launch persistent dirty edges");p.record(4);
    check(cub::DeviceScan::ExclusiveSum(p.scratch.data,scratch,p.edge_counts.data,p.offsets.data,static_cast<int>(q+1),p.stream),"scan persistent edges");
    compact_columns<<<blocks,256,0,p.stream>>>(q,k,p.lists.data,p.edge_counts.data,p.offsets.data,p.cols.data);
    check(cudaGetLastError(),"compact persistent edge columns");p.record(5);
    p.download(p.host_offsets.data,p.offsets.data,q+1,timing);p.record(6);
    check(cudaStreamSynchronize(p.stream),"wait for persistent edge counts");
    const auto edges=p.host_offsets.data[q];
    if(edges>q*static_cast<std::size_t>(k))throw std::runtime_error("invalid persistent edge count");
    p.host_cols.ensure(edges);p.record(7);
    p.download(p.host_normals.data,p.normals.data,3*p.n,timing);
    p.download(p.host_reliable.data,p.reliable.data,p.n,timing);
    p.download(p.host_cols.data,p.cols.data,edges,timing);p.record(8);
    check(cudaStreamSynchronize(p.stream),"wait for persistent graph");
    std::copy_n(p.host_normals.data,3*p.n,out.normals.data());
    std::copy_n(p.host_reliable.data,p.n,out.reliable.get());
    result.rows.resize(edges);
    if(edges)result.cols.assign(p.host_cols.data,p.host_cols.data+edges);
    result.runs.reserve(q+1);
    for(std::size_t i=0;i<q;++i){
      const auto a=p.host_offsets.data[i],b=p.host_offsets.data[i+1];
      if(a!=b){std::fill(result.rows.begin()+a,result.rows.begin()+b,p.queries[i]);result.runs.push_back(b);}
    }
    timing.gpu_upload_ms+=elapsed(p.events[0],p.events[1]);
    timing.neighbors_ms=elapsed(p.events[1],p.events[2]);timing.normals_ms=elapsed(p.events[2],p.events[3]);
    timing.edges_ms=elapsed(p.events[3],p.events[4]);timing.gpu_compact_ms=elapsed(p.events[4],p.events[5]);
    timing.gpu_download_ms+=elapsed(p.events[5],p.events[6])+elapsed(p.events[7],p.events[8]);
    timing.gpu_recalculate_ms=ms(Clock::now()-start);p.capacities(timing);
  }catch(...){cudaStreamSynchronize(p.stream);throw;}
  return result;
}
}  // namespace supermap_kernels
