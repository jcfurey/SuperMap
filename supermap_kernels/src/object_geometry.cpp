#include "supermap_kernels/object_geometry.hpp"
#include "spatial_grid.hpp"
#include "surface_math.hpp"
#include "pinhole_math.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace supermap_kernels {
namespace {
using detail::Cell;using detail::CellHash;
using Cells=std::unordered_set<Cell,CellHash>;
void validate_voxels(const double* p,std::size_t n,double size){
  if((n&&!p)||!(size>0)||!std::isfinite(size)||n>std::numeric_limits<std::size_t>::max()/3)
    throw std::invalid_argument("invalid object voxel input");
}
Cell voxel(const double* p,double size,double limit=4611686018427387904.){
  const double a=std::floor(p[0]/size),b=std::floor(p[1]/size),c=std::floor(p[2]/size);
  if(!(std::abs(a)<limit&&std::abs(b)<limit&&std::abs(c)<limit))
    throw std::invalid_argument("object coordinates exceed native voxel range");
  return {static_cast<std::int64_t>(a),static_cast<std::int64_t>(b),static_cast<std::int64_t>(c)};
}
double median(std::vector<double>& values) {
  auto mid=values.begin()+values.size()/2;
  std::nth_element(values.begin(),mid,values.end());
  if(values.size()%2)return *mid;
  return (*std::max_element(values.begin(),mid)+*mid)/2.;
}
double quantile(std::vector<double>& values,double q) {
  const double index=(values.size()-1)*q;
  const auto lo=static_cast<std::size_t>(std::floor(index));
  const auto hi=std::min(lo+1,values.size()-1);
  auto lower=values.begin()+static_cast<std::ptrdiff_t>(lo);
  std::nth_element(values.begin(),lower,values.end());
  const double a=*lower,b=hi==lo?a:*std::min_element(lower+1,values.end());
  const double t=index-lo,d=b-a;
  // NumPy's linear interpolation evaluates from the nearer endpoint.
  return t>=.5?b-d*(1.-t):a+d*t;
}
double iou(const double* a,const double* b,int d) {
  double inter=1.,va=1.,vb=1.;
  for(int i=0;i<d;++i) {
    inter*=std::max(0.,std::min(a[i+d],b[i+d])-std::max(a[i],b[i]));
    va*=std::max(0.,a[i+d]-a[i]);vb*=std::max(0.,b[i+d]-b[i]);
  }
  // A fixed epsilon has units of area or volume and breaks scale invariance.
  const double u=va+vb-inter;return u>0.?inter/u:0.;
}
bool contains_center(const double* outer,const double* inner,double margin) {
  for(int i=0;i<3;++i){const double c=(inner[i]+inner[i+3])/2.;
    if(!(c>=outer[i]-margin&&c<=outer[i+3]+margin))return false;}
  return true;
}
}  // namespace

ObjectDepthSamples collect_object_depth(const double* depth,const bool* mask,
    std::size_t height,std::size_t width,std::ptrdiff_t dr,std::ptrdiff_t dc,
    std::ptrdiff_t mr,std::ptrdiff_t mc,std::int64_t origin_u,std::int64_t origin_v,
    double mad_factor,double min_tolerance) {
  if((height&&width&&!depth)||height>static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())||
      width>static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())||
      !std::isfinite(mad_factor)||!std::isfinite(min_tolerance))
    throw std::invalid_argument("invalid object depth crop");
  if((width&&origin_u>std::numeric_limits<std::int64_t>::max()-static_cast<std::int64_t>(width-1))||
     (height&&origin_v>std::numeric_limits<std::int64_t>::max()-static_cast<std::int64_t>(height-1)))
    throw std::invalid_argument("object crop origin overflow");
  ObjectDepthSamples out;
  if(!height||!width)return out;
  for(std::size_t y=0;y<height;++y) {
    const auto* row=depth+static_cast<std::ptrdiff_t>(y)*dr;
    const auto* m=mask?mask+static_cast<std::ptrdiff_t>(y)*mr:nullptr;
    for(std::size_t x=0;x<width;++x) {
      if(m&&!m[static_cast<std::ptrdiff_t>(x)*mc])continue;
      const double z=row[static_cast<std::ptrdiff_t>(x)*dc];
      if(!std::isfinite(z)||z<=0)continue;
      out.u.push_back(origin_u+static_cast<std::int64_t>(x));
      out.v.push_back(origin_v+static_cast<std::int64_t>(y));out.z.push_back(z);
    }
  }
  if(mad_factor>0&&!out.z.empty()) {
    auto work=out.z;const double med=median(work);
    for(std::size_t i=0;i<out.z.size();++i)work[i]=std::abs(out.z[i]-med);
    const double tolerance=std::max(mad_factor*median(work),min_tolerance);
    std::size_t j=0;
    for(std::size_t i=0;i<out.z.size();++i)if(std::abs(out.z[i]-med)<=tolerance){
      out.u[j]=out.u[i];out.v[j]=out.v[i];out.z[j++]=out.z[i];}
    out.u.resize(j);out.v.resize(j);out.z.resize(j);
  }
  return out;
}
std::vector<double> lift_object_depth(const std::int64_t* u,const std::int64_t* v,const double* z,
    std::size_t n,double fx,double fy,double cx,double cy,double k01,double k10) {
  if((n&&(!u||!v||!z))||n>std::numeric_limits<std::size_t>::max()/3||
     !std::isfinite(fx)||!std::isfinite(fy)||!std::isfinite(cx)||!std::isfinite(cy)||
     !std::isfinite(k01)||!std::isfinite(k10))
    throw std::invalid_argument("invalid object lifting arrays/intrinsics");
  // Solve the top-left 2x2 calibration once with partial pivoting.
  // This handles skew without forming an inverse or a potentially
  // overflowing determinant. Preserve the rectified fast path exactly.
  const bool swap_rows=std::abs(k10)>std::abs(fx);
  if(swap_rows){std::swap(fx,k10);std::swap(k01,fy);}
  if(fx==0)throw std::invalid_argument("singular camera calibration");
  const double multiplier=k10/fx, pivot=fy-multiplier*k01;
  if(pivot==0||!std::isfinite(pivot))throw std::invalid_argument("singular camera calibration");
  std::vector<double> out(3*n);
  if(swap_rows||k01!=0||k10!=0) {
    for(std::size_t i=0;i<n;++i) {
      double a=(static_cast<double>(u[i])-cx)*z[i], b=(static_cast<double>(v[i])-cy)*z[i];
      if(swap_rows)std::swap(a,b);
      const double y=(b-multiplier*a)/pivot;
      out[3*i]=(a-k01*y)/fx;
      out[3*i+1]=y;
      out[3*i+2]=z[i];
    }
    return out;
  }
  for(std::size_t i=0;i<n;++i) {
    out[3*i]=(static_cast<double>(u[i])-cx)*z[i]/fx;
    out[3*i+1]=(static_cast<double>(v[i])-cy)*z[i]/fy;out[3*i+2]=z[i];
  }
  return out;
}
std::vector<std::int64_t> object_voxel_indices(const double* points,std::size_t n,double size) {
  validate_voxels(points,n,size);Cells occupied;occupied.reserve(n);
  std::vector<std::int64_t> out;out.reserve(n);
  for(std::size_t i=0;i<n;++i)if(occupied.insert(voxel(points+3*i,size)).second)out.push_back(i);
  return out;
}
bool object_has_distinct_voxels(const double* points,std::size_t n,double size,std::size_t minimum) {
  validate_voxels(points,n,size);
  if(!minimum)return true;
  if(n<minimum)return false;
  Cells occupied;occupied.reserve(std::min(n,minimum));
  for(std::size_t i=0;i<n;++i)if(occupied.insert(voxel(points+3*i,size)).second&&occupied.size()>=minimum)return true;
  return false;
}
std::vector<std::uint8_t> object_dominant_component(const double* points,std::size_t n,double size) {
  validate_voxels(points,n,size);
  // cKDTree in the reference represents cell coordinates as doubles.
  // Reject its extreme precision regime before dispatching to integer cells.
  std::unordered_map<Cell,std::size_t,CellHash> lookup;lookup.reserve(n);
  std::vector<Cell> keys;std::vector<Cell> per_point;per_point.reserve(n);
  for(std::size_t i=0;i<n;++i) {
    const auto key=voxel(points+3*i,size,4503599627370496.);
    per_point.push_back(key);
    if(lookup.emplace(key,0).second)keys.push_back(key);
  }
  std::sort(keys.begin(),keys.end());
  for(std::size_t i=0;i<keys.size();++i)lookup[keys[i]]=i;
  std::vector<std::size_t> parent(keys.size()),counts(keys.size(),0);
  std::iota(parent.begin(),parent.end(),0);
  auto root=[&](std::size_t i){while(parent[i]!=i){parent[i]=parent[parent[i]];i=parent[i];}return i;};
  for(std::size_t i=0;i<keys.size();++i) {
    const auto key=keys[i];
    for(int dx=-1;dx<=1;++dx)for(int dy=-1;dy<=1;++dy)for(int dz=-1;dz<=1;++dz) {
      const Cell other{key.x+dx,key.y+dy,key.z+dz};if(!(other<key))continue;
      auto it=lookup.find(other);if(it==lookup.end())continue;
      auto a=root(i),b=root(it->second);if(a!=b)parent[std::max(a,b)]=std::min(a,b);
    }
  }
  for(const auto& key:per_point)++counts[root(lookup.at(key))];
  if(!n)return {};
  const auto winner=static_cast<std::size_t>(std::max_element(counts.begin(),counts.end())-counts.begin());
  std::vector<std::uint8_t> out(n);
  for(std::size_t i=0;i<n;++i)out[i]=root(lookup.at(per_point[i]))==winner;
  return out;
}
std::array<double,6> object_bounds(const double* points,std::size_t n,double trim) {
  if(!points||!n||!(trim>=0&&trim<50))throw std::invalid_argument("invalid object bounds input");
  std::array<double,6> out{};
  std::vector<double> work;if(trim>0)work.resize(n);
  for(int d=0;d<3;++d) {
    double low=points[d],high=points[d];
    for(std::size_t i=0;i<n;++i){
      const auto v=points[3*i+d];
      if(!std::isfinite(v)||(v==0.&&std::signbit(v)))
        throw std::invalid_argument("unsupported nonfinite/signed-zero object bounds");
      if(trim>0)work[i]=v;
      else {low=low<v?low:v;high=high>v?high:v;}
    }
    if(trim>0) {
      low=quantile(work,trim/100.);high=quantile(work,(100.-trim)/100.);
    }
    out[d]=low;out[d+3]=high;
  }
  return out;
}
namespace {
// Median-split tree, with bounded leaf scans. The query asks only whether
// one measured return exists within the strict radius, not its identity
// or exact nearest distance. All pruning uses the same FP64 squared metric.
class SupportTree {
 public:
  SupportTree(const double* points,std::size_t n):points_(points),order_(n),axes_(n){
    std::iota(order_.begin(),order_.end(),std::size_t{0});build(0,n);
  }
  bool hit(const double* q,double r2)const{return hit_range(q,r2,0,order_.size());}
 private:
  static constexpr std::size_t leaf=16;
  void build(std::size_t begin,std::size_t end){
    if(end-begin<=leaf)return;
    double low[3],high[3];
    std::copy_n(points_+3*order_[begin],3,low);std::copy_n(low,3,high);
    for(auto i=begin+1;i<end;++i)for(int d=0;d<3;++d){
      const auto v=points_[3*order_[i]+d];low[d]=std::min(low[d],v);high[d]=std::max(high[d],v);}
    int axis=0;for(int d=1;d<3;++d)if(high[d]-low[d]>high[axis]-low[axis])axis=d;
    const auto mid=begin+(end-begin)/2;axes_[mid]=static_cast<std::uint8_t>(axis);
    std::nth_element(order_.begin()+begin,order_.begin()+mid,order_.begin()+end,
      [&](std::size_t a,std::size_t b){const auto x=points_[3*a+axis],y=points_[3*b+axis];return x<y||(x==y&&a<b);});
    build(begin,mid);build(mid+1,end);
  }
  bool hit_range(const double* q,double r2,std::size_t begin,std::size_t end)const{
    if(end-begin<=leaf){
      for(auto i=begin;i<end;++i)if(detail::squared_distance(points_+3*order_[i],q)<r2)return true;
      return false;
    }
    const auto mid=begin+(end-begin)/2;const auto* p=points_+3*order_[mid];
    if(detail::squared_distance(p,q)<r2)return true;
    const auto axis=axes_[mid];const double delta=q[axis]-p[axis];
    if(delta<0){
      if(hit_range(q,r2,begin,mid))return true;
      return delta*delta<r2&&hit_range(q,r2,mid+1,end);
    }
    if(hit_range(q,r2,mid+1,end))return true;
    return delta*delta<r2&&hit_range(q,r2,begin,mid);
  }
  const double* points_;std::vector<std::size_t> order_;std::vector<std::uint8_t> axes_;
};
}
std::vector<std::uint8_t> object_radius_hits(const double* reference,std::size_t nr,
    const double* query,std::size_t nq,double radius) {
  if((nr&&!reference)||(nq&&!query)||!std::isfinite(radius)||radius<0||
      nr>std::numeric_limits<std::size_t>::max()/3||nq>std::numeric_limits<std::size_t>::max()/3)
    throw std::invalid_argument("invalid object support radius");
  std::vector<std::uint8_t> out(nq,0);
  if(!nr||!nq||radius==0)return out;
  for(std::size_t i=0;i<3*nr;++i)if(!(std::abs(reference[i])<1e18*radius))throw std::invalid_argument("support reference out of grid range");
  for(std::size_t i=0;i<3*nq;++i)if(!(std::abs(query[i])<1e18*radius))throw std::invalid_argument("support query out of grid range");
  const double r2=radius*radius;
  if(nr<=4096/nq) {
    for(std::size_t i=0;i<nq;++i)for(std::size_t j=0;j<nr;++j)
      if(detail::squared_distance(reference+3*j,query+3*i)<r2){out[i]=1;break;}
    return out;
  }
  const SupportTree tree(reference,nr);
  for(std::size_t i=0;i<nq;++i)out[i]=tree.hit(query+3*i,r2);
  return out;
}
ObjectPointRecords fuse_object_records(const double* points,const double* log_odds,
    const double* membership,const double* support,const std::int64_t* captures,std::size_t old_count,
    const double* incoming,std::size_t incoming_count,double size,std::int64_t capture_id,bool track_support) {
  validate_voxels(points,old_count,size);validate_voxels(incoming,incoming_count,size);
  if((old_count&&(!log_odds||!membership||!captures||(track_support&&!support)))||
      incoming_count>std::numeric_limits<std::size_t>::max()-old_count)
    throw std::invalid_argument("invalid aligned object records");
  ObjectPointRecords out;Cells occupied;occupied.reserve(old_count+incoming_count);
  const auto append=[&](const double* p,double odds,double member,double count,std::int64_t capture) {
    if(!occupied.insert(voxel(p,size)).second)return;
    out.points.insert(out.points.end(),p,p+3);out.log_odds.push_back(odds);
    out.membership.push_back(member);out.captures.push_back(capture);
    if(track_support)out.support.push_back(count);
  };
  for(std::size_t i=0;i<old_count;++i)append(points+3*i,log_odds[i],membership[i],track_support?support[i]:0.,captures[i]);
  out.existing_count=out.captures.size();
  for(std::size_t i=0;i<incoming_count;++i)append(incoming+3*i,0.,0.,1.,capture_id);
  return out;
}

ObjectClassification classify_object_projection(const double* pixels,const double* projected_depth,
    std::size_t n,const double* depth,std::size_t h,std::size_t w,double tau,int window) {
  if((n&&(!pixels||!projected_depth))||(h&&w&&!depth)||!std::isfinite(tau)||tau<0||window<0||
      n>std::numeric_limits<std::size_t>::max()/2||(w&&h>std::numeric_limits<std::size_t>::max()/w)||
      h>static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())||
      w>static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
    throw std::invalid_argument("invalid object classification input");
  ObjectClassification out;
  out.states.assign(n,3);out.pixels.assign(2*n,-1);
  out.delta.assign(n,std::numeric_limits<double>::quiet_NaN());
  for(std::size_t i=0;i<n;++i) {
    const double x=pixels[2*i],y=pixels[2*i+1],z=projected_depth[i];
    if(!(std::isfinite(z)&&z>1e-6&&x>=-.5&&x<=static_cast<double>(w)-.5&&y>=-.5&&y<=static_cast<double>(h)-.5))continue;
    const double u0=detail::even_round(x),v0=detail::even_round(y);
    if(!(u0>=0&&u0<w&&v0>=0&&v0<h))continue;
    const auto u=static_cast<std::int64_t>(u0),v=static_cast<std::int64_t>(v0);
    out.pixels[2*i]=u;out.pixels[2*i+1]=v;
    const double sensor=depth[v*w+u];if(!(std::isfinite(sensor)&&sensor>0))continue;
    const double delta=z-sensor;out.delta[i]=delta;
    if(std::abs(delta)<=tau)out.states[i]=0;
    else if(delta>tau)out.states[i]=1;
    else if(delta< -tau) {
      double nearest=sensor;
      // Clipping repeated border samples does not change their minimum.
      const auto y1=std::max<std::int64_t>(0,v-window),y2=std::min<std::int64_t>(h-1,v+window);
      const auto x1=std::max<std::int64_t>(0,u-window),x2=std::min<std::int64_t>(w-1,u+window);
      for(auto yy=y1;yy<=y2;++yy)for(auto xx=x1;xx<=x2;++xx){
        const auto d=depth[yy*w+xx];if(std::isfinite(d)&&d>0)nearest=std::min(nearest,d);}
      if(z-nearest< -tau)out.states[i]=2;
    }
  }
  return out;
}
std::vector<double> object_box_iou_matrix(const double* a,std::size_t na,const double* b,
    std::size_t nb,int d) {
  if((d!=2&&d!=3)||(na&&!a)||(nb&&!b)||(nb&&na>std::numeric_limits<std::size_t>::max()/nb))
    throw std::invalid_argument("invalid object box matrix");
  std::vector<double> out(na*nb);
  for(std::size_t i=0;i<na;++i)for(std::size_t j=0;j<nb;++j)out[i*nb+j]=iou(a+2*d*i,b+2*d*j,d);
  return out;
}
ObjectCandidates object_3d_candidates(const double* objects,std::size_t no,const double* detections,
    std::size_t nd,const bool* compatible,double threshold,double margin) {
  if((no&&!objects)||(nd&&!detections)||(no&&nd&&!compatible)||(nd&&no>std::numeric_limits<std::size_t>::max()/nd))
    throw std::invalid_argument("invalid object candidate matrix");
  ObjectCandidates out;out.iou.assign(no*nd,0.);out.admissible.assign(no*nd,0);
  for(std::size_t i=0;i<no;++i)for(std::size_t j=0;j<nd;++j) {
    const auto k=i*nd+j;if(!compatible[k])continue;
    const auto* a=objects+6*i;const auto* b=detections+6*j;
    const double overlap=iou(a,b,3);out.iou[k]=overlap;
    out.admissible[k]=overlap>threshold||contains_center(a,b,margin)||contains_center(b,a,margin);
  }
  return out;
}
ObjectCandidatePairs object_3d_candidate_pairs(const double* objects,std::size_t no,
    const double* detections,std::size_t nd,const std::int64_t* offsets,
    const std::int64_t* labels,std::size_t nlabels,const std::int64_t* det_labels,
    double threshold,double margin) {
  if((no&&!objects)||(nd&&(!detections||!det_labels))||!offsets||(nlabels&&!labels)||
     no>std::numeric_limits<std::size_t>::max()/6||nd>std::numeric_limits<std::size_t>::max()/6||
     nlabels>static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())||
     offsets[0]!=0||offsets[no]!=static_cast<std::int64_t>(nlabels))
    throw std::invalid_argument("invalid compact object candidate inputs");
  for(std::size_t i=0;i<no;++i)if(offsets[i]<0||offsets[i+1]<offsets[i]||
      offsets[i+1]>static_cast<std::int64_t>(nlabels))
    throw std::invalid_argument("invalid object label offsets");
  for(std::size_t i=0;i<nlabels;++i)if(labels[i]<0)
    throw std::invalid_argument("invalid object label code");
  std::unordered_map<std::int64_t,std::vector<std::int64_t>> by_label;
  for(std::size_t j=0;j<nd;++j){
    if(det_labels[j]<-1)throw std::invalid_argument("invalid detection label code");
    if(det_labels[j]>=0)by_label[det_labels[j]].push_back(static_cast<std::int64_t>(j));
  }
  ObjectCandidatePairs out;
  std::vector<std::int64_t> columns;
  for(std::size_t i=0;i<no;++i){
    columns.clear();
    for(auto k=offsets[i];k<offsets[i+1];++k){
      auto it=by_label.find(labels[k]);if(it==by_label.end())continue;
      columns.insert(columns.end(),it->second.begin(),it->second.end());
    }
    std::sort(columns.begin(),columns.end());
    columns.erase(std::unique(columns.begin(),columns.end()),columns.end());
    const auto* a=objects+6*i;
    for(auto j:columns){
      const auto* b=detections+6*j;
      const double value=iou(a,b,3);
      if(value>threshold||contains_center(a,b,margin)||contains_center(b,a,margin)){
        out.rows.push_back(i);out.cols.push_back(j);out.iou.push_back(value);
      }
    }
  }
  return out;
}

}  // namespace supermap_kernels
