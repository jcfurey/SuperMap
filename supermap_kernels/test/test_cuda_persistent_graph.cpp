#include "supermap_kernels/cuda_surface_graph.hpp"
#include "supermap_kernels/cuda_projection.hpp"
#include <vector>

int main() {
  using namespace supermap_kernels;
  if(!cuda_projection_available())return 77;
  CudaPersistentWorkspace workspace;
  const SurfaceOptions opts{.11,.11,.9,.04,16,2,1};
  std::vector<double> p;
  std::vector<std::int64_t> old,current;
  for(int i=0;i<201;++i){p.insert(p.end(),{.1*i,0.,0.});if(i!=100){old.push_back(i);current.push_back(current.size());}}
  auto first=update_persistent_surface(nullptr,p.data(),201,nullptr,nullptr,0,opts,.5,true,{&workspace,true});
  if(!first.timing.used_gpu||first.snapshot->components.front()!=0||first.snapshot->components.back()!=0)return 1;
  auto split=p;split.erase(split.begin()+300,split.begin()+303);
  auto a=update_persistent_surface(first.snapshot,split.data(),200,old.data(),current.data(),200,opts,.5,true,{&workspace,true});
  auto b=update_persistent_surface(nullptr,split.data(),200,nullptr,nullptr,0,opts);
  if(!a.incremental||!a.timing.used_gpu||a.timing.gpu_halo_ms<=0||a.snapshot->components!=b.snapshot->components||
      a.snapshot->components.front()!=0||a.snapshot->components.back()!=1||a.snapshot->normals!=b.snapshot->normals)return 2;
  auto merged=update_persistent_surface(a.snapshot,p.data(),201,current.data(),old.data(),200,opts,.5,true,{&workspace,true});
  if(!merged.incremental||merged.snapshot->components!=first.snapshot->components||merged.snapshot->normals!=first.snapshot->normals)return 3;
  auto wide=opts;wide.max_neighbors=40;
  auto fallback=update_persistent_surface(nullptr,p.data(),201,nullptr,nullptr,0,wide,.5,true,{&workspace,true});
  return fallback.timing.used_gpu?4:0;
}
