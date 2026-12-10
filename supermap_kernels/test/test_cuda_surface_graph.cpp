#include "supermap_kernels/cuda_surface_graph.hpp"
#include "supermap_kernels/cuda_projection.hpp"
#include <vector>
int main(){
  using namespace supermap_kernels;
  if(!cuda_projection_available())return 77;
  CudaSurfaceWorkspace gpu;
  const double p[]={0,0,0,1,0,0,0,1,0};
  auto r=gpu.graph(p,3,2.,2.,3,.8,.04);
  if(r.rows!=std::vector<std::int32_t>{0,0,1,1,2,2} || r.cols!=std::vector<std::int32_t>{1,2,0,2,0,1} ||
     r.reliable!=std::vector<std::uint8_t>{1,1,1})return 1;
  for(int i=0;i<3;++i)if(r.normals[3*i]!=0||r.normals[3*i+1]!=0||r.normals[3*i+2]!=1)return 2;
  auto empty=gpu.graph(nullptr,0,2.,2.,3,.8,.04);
  if(!empty.normals.empty()||!empty.rows.empty())return 3;
  return gpu.graph(p,3,2.,2.,3,.8,.04).rows==r.rows?0:4;
}
