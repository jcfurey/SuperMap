#include "supermap_kernels/object_records.hpp"
#include "spatial_grid.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace supermap_kernels {
namespace {
template<class T>using Buffer=std::shared_ptr<ObjectRecordBuffer<T>>;
template<class T>Buffer<T> own(std::vector<T> values){return std::make_shared<ObjectRecordBuffer<T>>(std::move(values));}
template<class T>std::vector<T> copy_values(const T* p,std::size_t n){
  if(n&&!p)throw std::invalid_argument("null object record array");
  return n?std::vector<T>(p,p+n):std::vector<T>{};
}
template<class T>std::vector<T> copy_values(const Buffer<T>& b){return copy_values(b->data(),b->size());}
template<class T>Buffer<T> gather(const Buffer<T>& b,const std::int64_t* indices,std::size_t count,
                                  std::size_t stride=1){
  if(count>std::numeric_limits<std::size_t>::max()/stride)throw std::invalid_argument("object record gather overflow");
  std::vector<T> values(count*stride);
  for(std::size_t i=0;i<count;++i)std::copy_n(b->data()+stride*indices[i],stride,values.data()+stride*i);
  return own(std::move(values));
}
detail::Cell voxel_key(const double* p,double size){
  const double a=std::floor(p[0]/size),b=std::floor(p[1]/size),c=std::floor(p[2]/size);
  constexpr double limit=4611686018427387904.;
  if(!(std::abs(a)<limit&&std::abs(b)<limit&&std::abs(c)<limit))
    throw std::invalid_argument("object coordinates exceed native voxel range");
  return {static_cast<std::int64_t>(a),static_cast<std::int64_t>(b),static_cast<std::int64_t>(c)};
}
// NumPy maximum.at retains NaN and the second operand on equal values
// (including signed zero); initialize at zero just like the reference.
double numpy_max(double a,double b){return std::isnan(a)||a>b?a:b;}
}
ObjectRecordState::ObjectRecordState(Doubles points,Doubles odds,Doubles membership,Doubles support,
    Captures captures,std::size_t existing):points_(std::move(points)),log_odds_(std::move(odds)),
    membership_(std::move(membership)),support_(std::move(support)),captures_(std::move(captures)),
    existing_count_(existing){
  const auto n=size();
  if(points_->size()%3||log_odds_->size()!=n||membership_->size()!=n||
     (support_->size()&&support_->size()!=n)||(captures_->size()&&captures_->size()!=n)||existing>n)
    throw std::invalid_argument("unaligned native object records");
}
ObjectRecordPtr ObjectRecordState::adopt(ObjectPointRecords r){
  return ObjectRecordPtr(new ObjectRecordState(own(std::move(r.points)),own(std::move(r.log_odds)),
      own(std::move(r.membership)),own(std::move(r.support)),own(std::move(r.captures)),r.existing_count));
}
ObjectRecordPtr ObjectRecordState::spawn(const double* p,std::size_t n,std::int64_t capture,bool track_support){
  if(n>std::numeric_limits<std::size_t>::max()/3)throw std::invalid_argument("object point count overflow");
  ObjectPointRecords r;
  r.points=copy_values(p,n*3);r.log_odds.resize(n);r.membership.resize(n);r.captures.assign(n,capture);
  if(track_support)r.support.assign(n,1.);
  return adopt(std::move(r));
}
std::size_t ObjectRecordState::storage_bytes()const noexcept{
  return (points_->size()+log_odds_->size()+membership_->size()+support_->size())*sizeof(double)+
    captures_->size()*sizeof(std::int64_t);
}
std::array<bool,5> ObjectRecordState::shares(const ObjectRecordState& p)const noexcept{
  return {points_==p.points_,log_odds_==p.log_odds_,membership_==p.membership_,support_==p.support_,captures_==p.captures_};
}
ObjectRecordPtr ObjectRecordState::with(Doubles points,Doubles odds,Doubles membership,Doubles support,
                                        Captures captures,std::size_t existing)const{
  return ObjectRecordPtr(new ObjectRecordState(std::move(points),std::move(odds),std::move(membership),
      std::move(support),std::move(captures),existing));
}
void ObjectRecordState::check_support(bool track_support)const{
  if(!track_support&&support_->size())
    throw std::invalid_argument("untracked legacy support requires reference path");
}
ObjectRecordPtr ObjectRecordState::subset(const std::int64_t* ix,std::size_t count,bool track_support)const{
  check_support(track_support);
  if(count&&!ix)throw std::invalid_argument("null object subset indices");
  for(std::size_t i=0;i<count;++i)if(ix[i]<0||static_cast<std::uint64_t>(ix[i])>=size())
    throw std::invalid_argument("object subset index out of range");
  auto support=track_support?(support_->size()?gather(support_,ix,count):own(std::vector<double>(count,1.))):support_;
  auto captures=captures_->size()?gather(captures_,ix,count):own(std::vector<std::int64_t>(count,-1));
  return with(gather(points_,ix,count,3),gather(log_odds_,ix,count),gather(membership_,ix,count),support,captures,count);
}
ObjectRecordPtr ObjectRecordState::replace_points(const double* p,std::size_t n)const{
  if(n!=size())throw std::invalid_argument("object correction changes record count");
  return with(own(copy_values(p,n*3)),log_odds_,membership_,support_,captures_,existing_count_);
}
ObjectRecordPtr ObjectRecordState::clear_captures()const{
  return with(points_,log_odds_,membership_,support_,own(std::vector<std::int64_t>{}),existing_count_);
}
ObjectRecordPtr ObjectRecordState::copy()const{
  return with(own(copy_values(points_)),own(copy_values(log_odds_)),own(copy_values(membership_)),
    own(copy_values(support_)),own(copy_values(captures_)),existing_count_);
}
ObjectRecordPtr ObjectRecordState::fuse(const double* incoming,std::size_t count,double size_m,
                                         std::int64_t capture,bool track_support)const{
  check_support(track_support);
  // Avoid normalization allocations when the current buffers are aligned.
  std::vector<std::int64_t> missing_captures;
  std::vector<double> missing_support;
  if(!captures_->size())missing_captures.assign(size(),-1);
  if(track_support&&!support_->size())missing_support.assign(size(),1.);
  return adopt(fuse_object_records(points_->data(),log_odds_->data(),membership_->data(),
      support_->size()?support_->data():missing_support.data(),
      captures_->size()?captures_->data():missing_captures.data(),size(),incoming,count,size_m,capture,track_support));
}
ObjectRecordPtr ObjectRecordState::merge(const ObjectRecordState& other,double voxel_size,bool track_support)const{
  check_support(track_support);other.check_support(track_support);
  if(!(voxel_size>0)||!std::isfinite(voxel_size)||other.size()>std::numeric_limits<std::size_t>::max()-size())
    throw std::invalid_argument("invalid object merge input");
  const auto total=size()+other.size();
  if(total>std::numeric_limits<std::size_t>::max()/3)throw std::invalid_argument("object merge size overflow");
  ObjectPointRecords r;
  std::unordered_map<detail::Cell,std::size_t,detail::CellHash> cells;cells.reserve(total);
  auto append=[&](const ObjectRecordState& source){
    for(std::size_t i=0;i<source.size();++i){
      const auto* p=source.points_->data()+3*i;
      const auto key=voxel_key(p,voxel_size);
      const double count=source.support_->size()?source.support_->data()[i]:1.;
      auto [it,inserted]=cells.emplace(key,r.log_odds.size());
      if(!inserted){
        if(track_support)r.support[it->second]=numpy_max(r.support[it->second],count);
        continue;
      }
      r.points.insert(r.points.end(),p,p+3);
      r.log_odds.push_back(source.log_odds_->data()[i]);r.membership.push_back(source.membership_->data()[i]);
      r.captures.push_back(source.captures_->size()?source.captures_->data()[i]:-1);
      if(track_support)r.support.push_back(numpy_max(0.,count));
    }
  };
  append(*this);append(other);
  // Duplicate merge's cap considers ALL merged records existing.
  r.existing_count=r.log_odds.size();
  return adopt(std::move(r));
}
ObjectRecordChange ObjectRecordState::evidence(const std::int64_t* states,const std::int64_t* pixels,
                           const bool* inside,const ObjectEvidenceOptions& o)const{
  check_support(o.track_support);
  if(size()&&(!states||!pixels))throw std::invalid_argument("missing object evidence classification");
  if(!(o.log_min<=o.log_max)||!(o.membership_clamp>=0))throw std::invalid_argument("invalid object evidence clamp");
  ObjectRecordChange result;
  std::vector<double> odds(size()),member;
  if(inside)member.resize(size());
  std::vector<std::int64_t> keep;
  if(!o.preserve_body)keep.reserve(size());
  for(std::size_t i=0;i<size();++i){
    const auto state=states[i];
    const bool observable=state==0,disappeared=state==2;
    result.confirmed+=observable;result.seen_through+=disappeared;
    result.unread+=state==3&&pixels[2*i]>=0;
    odds[i]=std::clamp(log_odds_->data()[i]+(observable?o.hit:disappeared?o.miss:o.unknown),o.log_min,o.log_max);
    double m=membership_->data()[i];
    if(inside){
      if(observable)m+=inside[i]?o.inside:o.outside;
      member[i]=std::clamp(m,-o.membership_clamp,o.membership_clamp);m=member[i];
    }
    const bool contradicted=odds[i]<o.prune_odds;
    result.contradicted+=contradicted;
    if(!o.preserve_body&&!(contradicted||m<o.prune_membership))keep.push_back(static_cast<std::int64_t>(i));
  }
  result.state=with(points_,own(std::move(odds)),inside?own(std::move(member)):membership_,support_,captures_,existing_count_);
  if(!o.preserve_body&&keep.size()!=size()){
    result.removed=size()-keep.size();
    result.state=result.state->subset(keep.data(),keep.size(),o.track_support);
  }
  return result;
}
ObjectRecordChange ObjectRecordState::reinforce(const bool* hits,const bool* seen,double miss,double maximum,
                                                 double cull_at)const{
  if(size()&&!hits)throw std::invalid_argument("missing object measured-support hits");
  ObjectRecordChange result;std::vector<double> support(size());
  std::vector<std::int64_t> keep;
  if(miss>0)keep.reserve(size());
  for(std::size_t i=0;i<size();++i){
    double count=(support_->size()?support_->data()[i]:1.)+static_cast<double>(hits[i]);
    if(miss>0&&seen)count-=miss*static_cast<double>(seen[i]&&!hits[i]);
    if(maximum>0&&!std::isnan(count))count=count<maximum?count:maximum;
    support[i]=count;
    if(miss>0&&count>cull_at)keep.push_back(static_cast<std::int64_t>(i));
  }
  result.state=with(points_,log_odds_,membership_,own(std::move(support)),captures_,existing_count_);
  if(miss>0&&keep.size()!=size()){
    result.removed=size()-keep.size();
    result.state=result.state->subset(keep.data(),keep.size(),true);
  }
  return result;
}
}  // namespace supermap_kernels
