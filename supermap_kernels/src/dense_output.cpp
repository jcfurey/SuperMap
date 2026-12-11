#include "supermap_kernels/dense_output.hpp"
#include "supermap_kernels/persistent_graph.hpp"
#include "supermap_kernels/voxel_index.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace supermap_kernels {
namespace {

// A balanced k-d tree per region. A region ID is a key, never a scaled
// spatial coordinate. Equal distances select the first direct map row.
class RegionSeeds {
 public:
  RegionSeeds(const double* xyz, const VoxelLabels& labels, std::size_t count) : xyz_(xyz) {
    order_.reserve(count);
    const auto* r = labels.regions;
    for (std::size_t i=0; i<labels.n; ++i) {
      if (r[i]<0) continue;
      for (int k=0; k<3; ++k) {
        if (!std::isfinite(xyz[3*i+k])) throw std::invalid_argument("nonfinite propagation point");
      }
      if (labels.semantic[i]>0) order_.push_back(i);
    }
    std::sort(order_.begin(),order_.end(),[&](auto i,auto j) { return r[i]<r[j]; });
    for (std::size_t begin=0; begin<order_.size();) {
      const auto id = r[order_[begin]];
      auto end = begin+1;
      while (end<order_.size() && r[order_[end]]==id) ++end;
      regions_[id] = {begin,end};
      build(begin,end,0);
      begin = end;
    }
  }

  std::size_t nearest(const double* point, std::int32_t region, double& distance) const {
    const auto it = regions_.find(region);
    std::size_t winner = std::numeric_limits<std::size_t>::max();
    if (it!=regions_.end()) {
      find(it->second.first,it->second.second,0,point,winner,distance);
    }
    return winner;
  }

 private:
  void build(std::size_t begin, std::size_t end, int axis) {
    if (end-begin<=1) return;
    const auto mid = begin+(end-begin)/2;
    std::nth_element(order_.begin()+begin,order_.begin()+mid,order_.begin()+end,[&](auto i,auto j) {
      const auto a = xyz_[3*i+axis], b = xyz_[3*j+axis];
      return a==b ? i<j : a<b;
    });
    build(begin,mid,(axis+1)%3);
    build(mid+1,end,(axis+1)%3);
  }

  void find(std::size_t begin, std::size_t end, int axis, const double* p,
            std::size_t& winner, double& distance) const {
    if (begin==end) return;
    const auto mid = begin+(end-begin)/2;
    const auto row = order_[mid];
    const auto* q = xyz_+3*row;
    const double delta = p[axis]-q[axis];
    const double dx = p[0]-q[0], dy = p[1]-q[1], dz = p[2]-q[2];
    const double squared = dx*dx + dy*dy + dz*dz;
    const double d = std::isnormal(squared) ? std::sqrt(squared) : std::hypot(dx,dy,dz);
    if (d<distance || (d==distance && row<winner)) {
      distance = d;
      winner = row;
    }
    const int next = (axis+1)%3;
    if (delta<=0) {
      find(begin,mid,next,p,winner,distance);
      if (-delta<=distance) find(mid+1,end,next,p,winner,distance);
    } else {
      find(mid+1,end,next,p,winner,distance);
      if (delta<=distance) find(begin,mid,next,p,winner,distance);
    }
  }

  const double* xyz_;
  std::vector<std::size_t> order_;
  std::unordered_map<std::int32_t,std::pair<std::size_t,std::size_t>> regions_;
};
}  // namespace

RegisteredLabels reconcile_registered(const std::int64_t* previous_cells, const VoxelLabels& previous,
    const std::int64_t* cells, const VoxelLabels& current, const std::int32_t* vocabulary,
    std::size_t vocabulary_size, std::int64_t next_region, double stamp, double ttl) {
  const auto invalid = [](const VoxelLabels& v) {
    return v.n && (!v.regions || !v.semantic || !v.confidence || !v.stamp);
  };
  if (invalid(previous) || invalid(current) || !vocabulary_size || !vocabulary || vocabulary[0]!=0 ||
      !std::isfinite(stamp) || !(ttl>=0.) || !std::isfinite(ttl)) {
    throw std::invalid_argument("invalid registered label inputs");
  }
  const auto matches = match_voxel_cells(previous_cells,previous.n,cells,current.n);
  RegisteredLabels out;
  std::vector<std::int32_t> old_regions(current.n,-1);
  out.semantic.resize(current.n);
  if (current.n) {
    out.confidence.assign(current.confidence,current.confidence+current.n);
    out.stamp.assign(current.stamp,current.stamp+current.n);
  }
  for (std::size_t i=0; i<current.n; ++i) {
    const auto label = current.semantic[i];
    if (label<0 || static_cast<std::size_t>(label)>=vocabulary_size || vocabulary[label]<0) {
      throw std::invalid_argument("unmapped snapshot label");
    }
    out.semantic[i] = vocabulary[label];
  }
  for (std::size_t i=0; i<matches.old_index.size(); ++i) {
    const auto old = matches.old_index[i], row = matches.new_index[i];
    old_regions[row] = previous.regions[old];
    if (!out.semantic[row] && previous.semantic[old]>0 && stamp<=previous.stamp[old]+ttl) {
      out.semantic[row] = previous.semantic[old];
      out.confidence[row] = previous.confidence[old];
      out.stamp[row] = previous.stamp[old];
    }
  }
  auto stable = assign_stable_regions(current.regions,old_regions.data(),current.n,next_region);
  out.regions = std::move(stable.regions);
  out.next_region = stable.next_region;
  return out;
}

DenseOutput dense_output(const double* xyz, const VoxelLabels& labels, const std::int64_t* input_map,
                         const bool* visible, std::size_t n, std::optional<double> camera_stamp,
                         double radius, int workers) {
  const auto m = labels.n;
  if ((m && (!labels.regions || !labels.semantic || !labels.confidence || !labels.stamp || !xyz)) ||
      (n && (!input_map || !visible)) || m>std::numeric_limits<std::size_t>::max()/3 ||
      !(radius>=0) || !std::isfinite(radius) || (workers!=-1 && workers<1)) {
    throw std::invalid_argument("invalid dense output inputs");
  }
  DenseOutput result;
  auto& map = result.voxels;
  if (m) {
    map.semantic.assign(labels.semantic,labels.semantic+m);
    map.confidence.assign(labels.confidence,labels.confidence+m);
  }
  map.source.resize(m);
  // Region IDs in a long-running map may be much larger than its size.
  std::vector<std::uint8_t> present(m+1);
  std::unordered_set<std::int32_t> sparse;
  for (std::size_t i=0; i<m; ++i) {
    const auto id = labels.regions[i];
    if (id>=0) {
      if (static_cast<std::size_t>(id)<=m) {
        result.region_count += !present[id];
        present[id] = 1;
      } else {
        result.region_count += sparse.insert(id).second;
      }
    }
    if (labels.semantic[i]>0) {
      map.source[i] = 1;
      ++result.direct;
      if (camera_stamp && labels.stamp[i]<*camera_stamp-1.e-6) ++result.retained;
    }
  }
  if (radius>0 && result.direct && result.direct<m) {
    const RegionSeeds seeds(xyz,labels,result.direct);
    std::size_t propagated = 0;
#ifdef _OPENMP
    const int threads = workers==-1 ? omp_get_max_threads() : std::min(workers,omp_get_max_threads());
#pragma omp parallel for if(m>=16384) num_threads(threads) reduction(+:propagated) schedule(static)
#endif
    for (std::size_t i=0; i<m; ++i) {
      if (labels.semantic[i]!=0 || labels.regions[i]<0) continue;
      double distance = radius;
      const auto seed = seeds.nearest(xyz+3*i,labels.regions[i],distance);
      if (seed<m) {
        map.semantic[i] = labels.semantic[seed];
        map.confidence[i] = static_cast<float>(labels.confidence[seed]*(1.-distance/radius));
        map.source[i] = 2;
        ++propagated;
      }
    }
    result.propagated = propagated;
  }
  result.valid.resize(n);
  result.regions.resize(n,-1);
  result.input.semantic.resize(n);
  result.input.confidence.resize(n);
  result.input.source.resize(n);
  for (std::size_t i=0; i<n; ++i) {
    result.visible_count += visible[i];
    const auto index = input_map[i];
    if (index<0) continue;
    if (static_cast<std::size_t>(index)>=m) throw std::out_of_range("input voxel index out of bounds");
    result.valid[i] = 1;
    ++result.valid_count;
    result.regions[i] = labels.regions[index];
    result.input.semantic[i] = map.semantic[index];
    result.input.confidence[i] = map.confidence[index];
    result.input.source[i] = map.source[index];
  }
  return result;
}
}  // namespace supermap_kernels
