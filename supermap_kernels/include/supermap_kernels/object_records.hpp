#pragma once
#include "supermap_kernels/object_geometry.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <utility>

namespace supermap_kernels {

// Fixed-length allocations. A Python/ROS adapter can retain a buffer even
// after the object advances; no allocating mutation ever resizes a buffer.
// Direct writable views are supported for legacy callers under their lock.
template<class T> class ObjectRecordBuffer {
 public:
  explicit ObjectRecordBuffer(std::vector<T>&& values):values_(std::move(values)){}
  std::size_t size() const noexcept{return values_.size();}
  T* data() noexcept{return values_.data();}
  const T* data()const noexcept{return values_.data();}
 private:
  std::vector<T> values_;
};

class ObjectRecordState;
using ObjectRecordPtr=std::shared_ptr<ObjectRecordState>;

struct ObjectRecordChange {
  ObjectRecordPtr state;
  std::size_t confirmed=0,seen_through=0,unread=0,contradicted=0,removed=0;
};

struct ObjectEvidenceOptions {
  double hit,miss,unknown,log_min,log_max;
  double inside,outside,membership_clamp,prune_odds,prune_membership;
  bool preserve_body,track_support;
};

// One committed aligned point-record generation. Operations stage fresh
// changed buffers and share unchanged buffers; old generations remain
// usable. No object identity, lifecycle, or point-cap RNG policy is owned
// here. Absent support/capture arrays preserve the legacy map contract.
class ObjectRecordState {
 public:
  using Doubles=std::shared_ptr<ObjectRecordBuffer<double>>;
  using Captures=std::shared_ptr<ObjectRecordBuffer<std::int64_t>>;
  static ObjectRecordPtr adopt(ObjectPointRecords records);
  static ObjectRecordPtr spawn(const double* points,std::size_t n,std::int64_t capture,bool track_support);
  std::size_t size()const noexcept{return points_->size()/3;}
  std::size_t existing_count()const noexcept{return existing_count_;}
  std::size_t storage_bytes()const noexcept;
  const Doubles& points()const noexcept{return points_;}
  const Doubles& log_odds()const noexcept{return log_odds_;}
  const Doubles& membership()const noexcept{return membership_;}
  const Doubles& support()const noexcept{return support_;}
  const Captures& captures()const noexcept{return captures_;}
  std::array<bool,5> shares(const ObjectRecordState& previous)const noexcept;

  ObjectRecordPtr subset(const std::int64_t* indices,std::size_t count,bool track_support)const;
  ObjectRecordPtr replace_points(const double* points,std::size_t n)const;
  ObjectRecordPtr clear_captures()const;
  ObjectRecordPtr copy()const;
  ObjectRecordPtr fuse(const double* incoming,std::size_t count,double voxel_size,
                       std::int64_t capture,bool track_support)const;
  ObjectRecordPtr merge(const ObjectRecordState& other,double voxel_size,bool track_support)const;
  ObjectRecordChange evidence(const std::int64_t* states,const std::int64_t* pixels,
                               const bool* inside,const ObjectEvidenceOptions& options)const;
  ObjectRecordChange reinforce(const bool* hits,const bool* seen,double miss,double maximum,
                                double cull_at)const;
 private:
  ObjectRecordState(Doubles points,Doubles log_odds,Doubles membership,Doubles support,
                     Captures captures,std::size_t existing_count);
  ObjectRecordPtr with(Doubles points,Doubles log_odds,Doubles membership,Doubles support,
                       Captures captures,std::size_t existing_count)const;
  void check_support(bool track_support)const;
  Doubles points_,log_odds_,membership_,support_;
  Captures captures_;
  std::size_t existing_count_;
};

}  // namespace supermap_kernels
