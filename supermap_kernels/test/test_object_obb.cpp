#include "supermap_kernels/object_obb.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
using namespace supermap_kernels;
int main() {
  constexpr double yaw=.43,pi=3.14159265358979323846;
  std::vector<double> points;
  for(int i=0;i<21;++i)for(int j=0;j<15;++j){
    const double x=-1.+.1*i,y=.5,z=.1*j;
    points.insert(points.end(),{4.+x*std::cos(yaw)-y*std::sin(yaw),
      -2.+x*std::sin(yaw)+y*std::cos(yaw),.3+z});
  }
  const auto n=points.size()/3;
  auto normal=object_surface_normals(points.data(),n,.35,32,5,.08);
  if(std::count(normal.reliable.begin(),normal.reliable.end(),1)<n*9/10)return 1;
  const std::vector<double> weights(n,1.);
  ObjectObbOptions opts{.1,0.,.35,4.,.8,18.*pi/180.,.5,.7,6,2};
  auto fit=fit_gravity_object_box(points.data(),normal.normals.data(),normal.reliable.data(),
      normal.planarity.data(),weights.data(),n,opts);
  if(!fit.valid()||std::abs(fit.yaw-yaw)>1e-9||fit.consensus<.99||
     std::abs(fit.center[0]-(4.-.5*std::sin(yaw)))>1e-9||
     std::abs(fit.center[1]-(-2.+.5*std::cos(yaw)))>1e-9||
     fit.dimensions[1]>.15||fit.dimensions[0]<2.)return 2;
  for(auto& v:normal.normals)v=-v;
  fit=fit_gravity_object_box(points.data(),normal.normals.data(),normal.reliable.data(),
      normal.planarity.data(),weights.data(),n,opts,yaw+pi);
  if(!fit.valid()||std::abs(std::remainder(fit.yaw-yaw-pi,2*pi))>1e-9)return 3;
  std::fill(normal.reliable.begin(),normal.reliable.end(),0);
  fit=fit_gravity_object_box(points.data(),normal.normals.data(),normal.reliable.data(),
      normal.planarity.data(),weights.data(),n,opts,yaw);
  if(fit.valid()||fit.status!=ObjectObbStatus::InsufficientNormals)return 4;
  try{object_surface_normals(points.data(),n,0.,32,5,.08);return 5;}
  catch(const std::invalid_argument&){}
  return 0;
}
