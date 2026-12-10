#include "supermap_kernels/persistent_graph.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

int main() {
  using namespace supermap_kernels;
  const SurfaceOptions opts{.21,.21,.9,.05,16,2,2};
  std::vector<double> points;
  // Two separated planar grids. One corner moves in the first grid.
  for(int g=0;g<2;++g)
    for(int x=0;x<12;++x)
      for(int y=0;y<12;++y) {
        points.push_back(10.*g+.1*x); points.push_back(.1*y); points.push_back(0.);
      }
  const auto n=points.size()/3;
  auto first=update_persistent_surface(nullptr,points.data(),n,nullptr,nullptr,0,opts);
  if(first.incremental||first.snapshot->size()!=n||first.snapshot->components.front()!=0||
      first.snapshot->components.back()!=1) return 1;
  std::vector<std::int64_t> indices(n);
  for(std::size_t i=0;i<n;++i)indices[i]=i;
  auto same=update_persistent_surface(first.snapshot,points.data(),n,indices.data(),indices.data(),n,opts);
  if(!same.incremental||same.dirty_voxels||same.snapshot!=first.snapshot) return 2;
  points[2]=.01;
  auto incremental=update_persistent_surface(first.snapshot,points.data(),n,indices.data(),indices.data(),n,opts);
  auto full=update_persistent_surface(nullptr,points.data(),n,nullptr,nullptr,0,opts);
  if(!incremental.incremental||incremental.dirty_voxels>=n/2||first.snapshot->points[2]!=0.||
      incremental.snapshot->points!=full.snapshot->points||incremental.snapshot->normals!=full.snapshot->normals||
      incremental.snapshot->components!=full.snapshot->components) return 3;
  auto edges=[](const PersistentSurfaceSnapshot& s){
    std::vector<std::pair<std::int32_t,std::int32_t>> result;
    for(std::size_t i=0;i<s.rows.size();++i)result.emplace_back(s.rows[i],s.cols[i]);
    std::sort(result.begin(),result.end());return result;
  };
  if(edges(*incremental.snapshot)!=edges(*full.snapshot))return 4;
  for(std::size_t i=0;i<n;++i)if(incremental.snapshot->reliable[i]!=full.snapshot->reliable[i])return 5;
  // Equal-count overlaps: lowest component, then old-region ID wins.
  const std::int32_t components[]={0,0,1,1,2,-1},previous[]={4,5,4,5,-1,5};
  auto assigned=assign_stable_regions(components,previous,6,6);
  if(assigned.regions!=std::vector<std::int32_t>{4,4,5,5,6,-1}||assigned.next_region!=7)return 6;
  const std::int64_t old[]={0,2},current[]={1,3},observed[]={0,3},captures[]={11,12,13};
  const std::int32_t regions[]={5,6,7},semantic[]={2,3,4};
  const float confidence[]={.7f,.8f,.9f};
  const double stamps[]={1.,3.,8.};
  auto metadata=remap_voxel_metadata(4,3,old,current,2,observed,2,captures,regions,semantic,confidence,stamps,14,10.,4.);
  if(metadata.captures!=std::vector<std::int64_t>{14,11,-1,14}||
      metadata.old_regions!=std::vector<std::int32_t>{-1,5,-1,7}||
      metadata.semantic!=std::vector<std::int32_t>{0,0,0,4}||
      metadata.confidence!=std::vector<float>{0,0,0,.9f}||metadata.label_stamp[1]!=1.)return 7;
  try{
    const std::int64_t bad[]={1,0};
    update_persistent_surface(first.snapshot,points.data(),n,bad,current,2,opts);
    return 8;
  }catch(const std::invalid_argument&){}
  return 0;
}
