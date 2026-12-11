#include "supermap_kernels/object_geometry.hpp"
#include <cmath>
#include <limits>
#include <vector>

int main() {
  using namespace supermap_kernels;
  const double depth[]={1.,0.,2.,99., 1.1,1.2,8.,99.};
  const bool mask[]={true,true,false,false,true,true,true,false};
  auto samples=collect_object_depth(depth,mask,2,3,4,1,4,1,10,20,2.,.05);
  if(samples.u!=std::vector<std::int64_t>{10,10,11}||
      samples.v!=std::vector<std::int64_t>{20,21,21}||samples.z!=std::vector<double>{1.,1.1,1.2})return 1;
  auto lifted=lift_object_depth(samples.u.data(),samples.v.data(),samples.z.data(),3,2.,2.,10.,20.);
  if(lifted[0]!=0.||lifted[1]!=0.||lifted[2]!=1.)return 2;
  const std::int64_t u[]={6},v[]={5};
  const double z0[]={2.};
  if(lift_object_depth(u,v,z0,1,10.,10.,0.,0.,2.,0.)!=std::vector<double>{1.,1.,2.})return 21;
  const double p[]={.01,0,0,.02,0,0,.21,0,0,3.01,0,0,3.02,0,0};
  auto first=object_voxel_indices(p,5,.1);
  if(first!=std::vector<std::int64_t>{0,2,3}||!object_has_distinct_voxels(p,5,.1,3)||
     object_has_distinct_voxels(p,5,.1,4))return 3;
  if(object_dominant_component(p,5,.1)!=std::vector<std::uint8_t>{1,1,0,0,0})return 4;
  const double q[]={0,0,0,.25,0,0,std::nextafter(.25,0.),0,0};
  if(object_radius_hits(q,1,q,3,.25)!=std::vector<std::uint8_t>{1,0,1})return 5;
  const double old[]={.01,0,0,.21,0,0},incoming[]={.02,0,0,.31,0,0};
  const double odds[]={2.,-1.},membership[]={.5,.7},support[]={3.,1.};
  const std::int64_t capture[]={11,12};
  auto fused=fuse_object_records(old,odds,membership,support,capture,2,incoming,2,.1,13,true);
  if(fused.existing_count!=2||fused.captures!=std::vector<std::int64_t>{11,12,13}||
     fused.log_odds!=std::vector<double>{2.,-1.,0.}||fused.support!=std::vector<double>{3.,1.,1.})return 6;
  const double pixels[]={.5,.0,1.,0.,2.,0.,4.,0.},z[]={2.,3.,2.,1.},image[]={2.,1.,0.};
  auto states=classify_object_projection(pixels,z,4,image,1,3,.1,1);
  if(states.states!=std::vector<std::int64_t>{0,1,3,3}||
      states.pixels!=std::vector<std::int64_t>{0,0,1,0,2,0,-1,-1}||
      !std::isnan(states.delta[2]))return 7;
  const double a[]={0,0,0,2,2,2},b[]={1,1,1,3,3,3};
  const bool compatible[]={true};
  auto candidates=object_3d_candidates(a,1,b,1,compatible,.01,.0);
  if(!candidates.admissible[0]||candidates.iou[0]!=1./15.)return 8;
  return 0;
}
