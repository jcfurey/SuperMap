#include "supermap_kernels/object_depth.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace supermap_kernels;

int main() {
  const double readings[]{0., -1., .5, 1., 3., 9., std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()};
  double filtered[8]{};
  filter_depth(readings,8,1.,3.,filtered);
  const double expected[]{0., 0., 0., 1., 3., 0., 0., 0.};
  if(!std::equal(filtered,filtered+8,expected)||readings[2]!=.5)return 10;
  // Padded, unaligned organized cloud, including a nonfinite return and
  // signed zero. Byte order is explicit, independent of host endianness.
  std::vector<std::uint8_t> raw(56,0);
  auto field=[&](std::size_t off,std::uint32_t value){
    for(int i=0;i<4;++i)raw[off+i]=static_cast<std::uint8_t>(value>>(24-8*i));
  };
  field(1,0x3f800000);field(5,0x80000000);field(9,0x40000000);
  field(29,0x7fc00000);field(33,0x3f800000);field(37,0x40000000);
  const CloudLayout layout{1,2,16,28,true,{{{1,7},{5,7},{9,7}}}};
  auto points=decode_object_cloud(raw.data(),raw.size(),layout,true);
  if(points.size()!=4||points[0]!=1.||points[1]!=0.||!std::signbit(points[1])||
      points[2]!=2.||points[3]!=1.)return 1;
  try{decode_object_cloud(raw.data(),raw.size()-1,layout,false);return 2;}
  catch(const std::invalid_argument&){}
  CpuObjectDepthWorkspace workspace;
  // Explicit measured return arrangement: dense support protects 2x2
  // far surface, but isolated 3m return is hidden.
  const std::vector<double> z{1,3,3,3,3,3,5,6,7,8,9};
  std::vector<double> hx{2,9,12,9,12,3,37.5,39,-3.5,-4.000000001,76.5};
  std::vector<double> hy{3,9,9,12,12,9,0,0,0,0,0};
  ObjectDepthOptions o{9,8,1,8,10.,.3,.3};
  std::vector<double> depth(72);
  workspace.rasterize(hx.data(),hy.data(),z.data(),z.size(),o,depth.data());
  if(depth[3*9+2]!=1.||depth[3*9+1]!=0.||depth[2*9+2]!=0.)return 3;
  for(int y=3;y<=4;++y)for(int x=3;x<=4;++x)if(depth[y*9+x]!=3.)return 4;
  o.radius_m=0.;std::fill(depth.begin(),depth.end(),0.);
  workspace.rasterize(hx.data(),hy.data(),z.data(),z.size(),o,depth.data());
  if(depth[8]!=5.||depth[6]!=6.||depth[0]!=7.)return 5;
  o.radius_m=.3;std::fill(depth.begin(),depth.end(),0.);
  const double origin=0.,fresh=4.;
  workspace.rasterize(&origin,&origin,&fresh,1,o,depth.data());
  if(depth.front()!=4.||std::count(depth.begin(),depth.end(),0.)!=71)return 6;
  return 0;
}
