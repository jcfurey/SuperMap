#include "supermap_kernels/object_depth.hpp"
#include "supermap_kernels/cuda_projection.hpp"
#include <algorithm>
#include <limits>
#include <random>
#include <vector>

using namespace supermap_kernels;
int main(){
  if(!cuda_projection_available())return 77;
  CpuObjectDepthWorkspace cpu;CudaObjectDepthWorkspace gpu;
  std::mt19937 rng(71);std::uniform_real_distribution<double> pixel(-30.,160.),depth(.01,20.);
  for(int n:{5000,11,2500,7000,0}){
    std::vector<double> hx(n),hy(n),z(n);
    for(int i=0;i<n;++i){z[i]=depth(rng);hx[i]=pixel(rng)*z[i];hy[i]=pixel(rng)*z[i];}
    if(n>0){
      z[0]=std::numeric_limits<double>::infinity();
      z[1]=std::numeric_limits<double>::quiet_NaN();
      hx[2]=std::numeric_limits<double>::infinity();
      z[3]=-1.;
      hx[4]=-.5*z[4];hy[4]=0.;
    }
    for(int grid:{1,3,7})for(double radius:{0.,.27,.8}){
      ObjectDepthOptions o{131+n%17,89+n%9,grid,8,91.,radius,.3};
      std::vector<double> a(o.width*o.height),b(a.size());
      cpu.rasterize(hx.data(),hy.data(),z.data(),n,o,a.data());
      gpu.rasterize(hx.data(),hy.data(),z.data(),n,o,b.data());
      if(a!=b)return 1;
      const auto ct=cpu.last_timing(),gt=gpu.last_timing();
      if(ct.projected!=gt.projected||ct.surviving!=gt.surviving||
         gt.upload_bytes!=24*static_cast<std::size_t>(n)||gt.download_bytes!=4*static_cast<std::size_t>(n))return 2;
    }
  }
  return 0;
}
