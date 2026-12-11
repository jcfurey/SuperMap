#include "supermap_kernels/object_obb.hpp"
#include "supermap_kernels/object_geometry.hpp"
#include "spatial_grid.hpp"
#include "surface_math.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace supermap_kernels {
namespace {
using detail::Cell;using detail::CellHash;using detail::Grid;using detail::Index;
constexpr double pi=3.141592653589793238462643383279502884;
constexpr double quarter=pi/2.;
void check_points(const double* points,std::size_t n,double scale){
  if((n&&!points)||n>std::numeric_limits<std::size_t>::max()/3||
     n>static_cast<std::size_t>(std::numeric_limits<Index>::max())||
     !(scale>0.)||!std::isfinite(scale)||!std::isfinite(scale*scale))
    throw std::invalid_argument("invalid object normal coordinates/scale");
  for(std::size_t i=0;i<3*n;++i)if(!(std::isfinite(points[i])&&std::abs(points[i]/scale)<1e18))
    throw std::invalid_argument("object coordinates exceed normal grid range");
}
double wrap(double angle,double period){
  double out=std::fmod(angle+period/2.,period);
  if(out<0.)out+=period;
  return out-period/2.;
}
struct Direction {double x,y,w;std::size_t patch;};

// In fourth-angle space the four equivalent box directions coincide.
// Every maximal set of inliers fits in a circular arc of length 2*limit
// starting at an observed angle. Sweep these arcs once after sorting.
std::pair<double,double> modal_direction(const std::vector<Direction>& samples,
                                         double gx,double gy,double limit) {
  struct Vote {double theta,w;};
  std::vector<Vote> votes;
  votes.reserve(samples.size());
  for(const auto& s:samples)votes.push_back({std::atan2(s.y,s.x),s.w});
  std::stable_sort(votes.begin(),votes.end(),[](Vote a,Vote b){return a.theta<b.theta;});
  const auto n=votes.size();
  const auto angle=[&](std::size_t i){return i<n?votes[i].theta:votes[i-n].theta+2.*pi;};
  std::size_t end=0;
  double score=0.,best=-1.,best_align=-std::numeric_limits<double>::infinity();
  std::pair<double,double> winner{1.,0.};
  for(std::size_t start=0;start<n;++start){
    while(end<start+n&&angle(end)-angle(start)<=2.*limit){
      score+=votes[end<n?end:end-n].w;
      ++end;
    }
    if(score>=best){
      const double mid=(angle(start)+angle(end-1))*.5;
      const double x=std::cos(mid),y=std::sin(mid),align=x*gx+y*gy;
      if(score>best||align>best_align){
        best=score;best_align=align;winner={x,y};
      }
    }
    if(end==start+n)break;
    score-=votes[start].w;
  }
  return winner;
}

double angular_distance(const Direction& s,double x,double y) {
  // acos(dot) loses the angle when the dot rounds to one.
  return std::atan2(std::abs(s.x*y-s.y*x),s.x*x+s.y*y);
}
}
ObjectNormalCloud object_surface_normals(const double* points,std::size_t n,
    double radius,int max_neighbors,int min_neighbors,double min_planarity){
  check_points(points,n,radius);
  if(min_neighbors<3||max_neighbors<min_neighbors||
     !(min_planarity>=0.&&min_planarity<=1.))
    throw std::invalid_argument("invalid object normal policy");
  ObjectNormalCloud out;
  out.normals.resize(3*n);out.planarity.resize(n);out.reliable.resize(n);out.neighbors.resize(n);
  if(!n)return out;
  const Grid grid(points,static_cast<Index>(n),radius,true);
  const auto k=std::min(n,static_cast<std::size_t>(max_neighbors));
  const double r2=radius*radius;
  std::vector<std::pair<std::size_t,std::size_t>> ranges;
  std::vector<std::pair<double,Index>> found;
  for(const auto& group:grid.groups()){
    grid.neighbourhood(group.cell,ranges);
    for(auto pos=group.begin;pos<group.end;++pos){
      const auto i=grid.point_index(pos);const auto* p=grid.coords(pos);
      found.clear();
      for(const auto& range:ranges)for(auto j=range.first;j<range.second;++j){
        const double d2=detail::squared_distance(grid.coords(j),p);
        if(d2<r2)found.emplace_back(d2,grid.point_index(j));
      }
      if(found.size()>k){
        std::nth_element(found.begin(),found.begin()+static_cast<std::ptrdiff_t>(k),found.end());
        found.resize(k);
      }
      std::sort(found.begin(),found.end());
      double eigen[3];bool reliable=false;
      detail::normal_from(points,found.size(),[&](std::size_t j){return found[j].second;},
                          out.normals.data()+3*i,&reliable,eigen);
      const double quality=std::clamp((eigen[1]-eigen[0])/std::max(eigen[2],1e-12),0.,1.);
      out.neighbors[i]=static_cast<std::int32_t>(found.size());out.planarity[i]=quality;
      out.reliable[i]=reliable&&found.size()>=static_cast<std::size_t>(min_neighbors)&&std::isfinite(quality)&&
                     quality>=min_planarity;
    }
  }
  return out;
}
ObjectObb fit_gravity_object_box(const double* points,const double* normals,
    const std::uint8_t* reliable,const double* planarity,const double* weight,
    std::size_t n,const ObjectObbOptions& o,double previous_yaw){
  check_points(points,n,o.patch_size);
  if((n&&(!normals||!reliable||!planarity||!weight))||
     !(o.voxel_size>0.&&std::isfinite(o.voxel_size))||
     !(o.trim_percentile>=0.&&o.trim_percentile<50.)||
     !(o.patch_vote_cap>0.&&std::isfinite(o.patch_vote_cap))||
     !(o.min_horizontal>0.&&o.min_horizontal<=1.)||
     !(o.angular_tolerance>0.&&o.angular_tolerance<pi/4.)||
     !(o.min_consensus>=0.&&o.min_consensus<=1.)||
     !(o.min_inlier_fraction>0.&&o.min_inlier_fraction<=1.)||!o.min_normals||!o.min_patches)
    throw std::invalid_argument("invalid oriented object box policy");
  ObjectObb out;out.supported_points=n;
  std::vector<Direction> samples;samples.reserve(n);
  std::vector<double> patch_weights;
  std::unordered_map<Cell,std::size_t,CellHash> patches;patches.reserve(n);
  // Anchor patch cells at the observed minimum, not an arbitrary first
  // point: a compact patch smaller than the cell must not straddle up to
  // eight cells solely because of original scan order.
  std::array<double,3> origin{};
  if(n){std::copy_n(points,3,origin.begin());
    for(std::size_t i=0;i<n;++i)for(int d=0;d<3;++d)origin[d]=std::min(origin[d],points[3*i+d]);}
  for(std::size_t i=0;i<n;++i){
    if(!std::isfinite(weight[i])||weight[i]<0.||!std::isfinite(planarity[i])||planarity[i]<0.||planarity[i]>1.)
      throw std::invalid_argument("invalid oriented box point weight/planarity");
    if(!reliable[i])continue;
    ++out.reliable_normals;
    const auto* v=normals+3*i;
    const double horizontal=std::hypot(v[0],v[1]),length=std::hypot(horizontal,v[2]);
    if(!(std::isfinite(length)&&length>0.&&horizontal>=o.min_horizontal*length))continue;
    const double w=weight[i]*planarity[i];if(!(w>0.&&std::isfinite(w)))continue;
    ++out.horizontal_normals;
    const auto* p=points+3*i;
    const Cell cell{static_cast<Index>(std::floor((p[0]-origin[0])/o.patch_size)),
                    static_cast<Index>(std::floor((p[1]-origin[1])/o.patch_size)),
                    static_cast<Index>(std::floor((p[2]-origin[2])/o.patch_size))};
    auto [it,inserted]=patches.emplace(cell,patch_weights.size());
    if(inserted)patch_weights.push_back(0.);
    patch_weights[it->second]+=w;
    const double angle=4.*std::atan2(v[1],v[0]);
    samples.push_back({std::cos(angle),std::sin(angle),w,it->second});
  }
  out.patches=patch_weights.size();
  if(out.horizontal_normals<o.min_normals)return out;
  if(out.patches<o.min_patches){out.status=ObjectObbStatus::InsufficientPatches;return out;}
  double total=0.,gx=0.,gy=0.;
  for(auto& s:samples){
    s.w*=std::min(1.,o.patch_vote_cap/patch_weights[s.patch]);
    total+=s.w;gx+=s.w*s.x;gy+=s.w*s.y;
  }
  if(!(total>0.&&std::isfinite(total)))return out;
  out.consensus=std::min(1.,std::hypot(gx,gy)/total);
  // atan2, angle folding and refinement can each round an observation
  // on the inclusive boundary. Allow roundoff in fourth-angle radians.
  const double limit=4.*o.angular_tolerance + 64.*std::numeric_limits<double>::epsilon();
  // A coherent face needs no sort. Otherwise refine the densest arc
  // using just its weighted inliers, preserving input reduction order.
  double sx=gx,sy=gy;
  if((gx==0.&&gy==0.)||std::any_of(samples.begin(),samples.end(),[&](const Direction& s){
       return angular_distance(s,gx,gy)>limit;
     })){
    const auto [bx,by]=modal_direction(samples,gx,gy,limit);
    sx=sy=0.;
    for(const auto& s:samples)if(angular_distance(s,bx,by)<=limit){sx+=s.w*s.x;sy+=s.w*s.y;}
  }
  const double norm=std::hypot(sx,sy);
  if(!(norm>0.&&std::isfinite(norm))){out.status=ObjectObbStatus::AmbiguousDirections;return out;}
  const double x=sx/norm,y=sy/norm;
  double inliers=0.,error=0.;
  for(const auto& s:samples){
    const double distance=angular_distance(s,x,y);
    if(distance>limit)continue;
    const double d=distance/4.;
    inliers+=s.w;error+=s.w*d*d;
  }
  out.inlier_fraction=std::min(1.,inliers/total);
  out.angular_rms=inliers>0.?std::sqrt(error/inliers):0.;
  if(out.consensus<o.min_consensus||out.inlier_fraction<o.min_inlier_fraction){
    out.status=ObjectObbStatus::AmbiguousDirections;return out;
  }
  double yaw=wrap(std::atan2(sy,sx)/4.,quarter);
  if(std::isfinite(previous_yaw)){
    const double previous=wrap(previous_yaw,2.*pi);
    yaw=wrap(yaw+std::round((previous-yaw)/quarter)*quarter,2.*pi);
  }
  const auto bounds=gravity_obb_bounds(points,n,o.voxel_size,o.trim_percentile,yaw);
  std::copy_n(bounds.begin(),3,out.center.begin());
  std::copy_n(bounds.begin()+3,3,out.dimensions.begin());
  out.yaw=yaw;out.status=ObjectObbStatus::Valid;
  return out;
}
std::array<double,6> gravity_obb_bounds(const double* points,std::size_t n,
    double voxel_size,double trim_percentile,double yaw){
  if(!n||!points||n>std::numeric_limits<std::size_t>::max()/3||
     !(voxel_size>0.&&std::isfinite(voxel_size))||
     !(trim_percentile>=0.&&trim_percentile<50.)||!std::isfinite(yaw))
    throw std::invalid_argument("invalid fixed-yaw oriented box input");
  for(std::size_t i=0;i<3*n;++i)if(!std::isfinite(points[i]))
    throw std::invalid_argument("nonfinite oriented box point");
  const double c=std::cos(yaw),s=std::sin(yaw);
  std::vector<double> local(3*n);
  for(std::size_t i=0;i<n;++i){
    const double dx=points[3*i]-points[0],dy=points[3*i+1]-points[1],dz=points[3*i+2]-points[2];
    local[3*i]=c*dx+s*dy;local[3*i+1]=-s*dx+c*dy;local[3*i+2]=dz;
    for(int d=0;d<3;++d)if(local[3*i+d]==0.)local[3*i+d]=0.; // canonical signed zero
  }
  const auto bounds=object_bounds(local.data(),n,trim_percentile);
  const double mx=(bounds[0]+bounds[3])/2.,my=(bounds[1]+bounds[4])/2.;
  const std::array<double,3> center{points[0]+c*mx-s*my,points[1]+s*mx+c*my,points[2]+(bounds[2]+bounds[5])/2.};
  const double pad_xy=voxel_size*(std::abs(c)+std::abs(s));
  const std::array<double,3> dimensions{bounds[3]-bounds[0]+pad_xy,bounds[4]-bounds[1]+pad_xy,bounds[5]-bounds[2]+voxel_size};
  for(auto d:dimensions)if(!(d>0.&&std::isfinite(d)))throw std::invalid_argument("invalid oriented box extent");
  for(auto d:center)if(!std::isfinite(d))throw std::invalid_argument("invalid oriented box center");
  return {center[0],center[1],center[2],dimensions[0],dimensions[1],dimensions[2]};
}

} // namespace supermap_kernels
