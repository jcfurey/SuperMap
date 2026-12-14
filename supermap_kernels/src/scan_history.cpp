#include "supermap_kernels/scan_history.hpp"
#include "supermap_kernels/voxel_index.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace supermap_kernels {
namespace {

bool finite(const double* p) {
  return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

bool cell_at(const double* p, double size, VoxelCell& cell) {
  const auto x=std::floor(p[0]/size), y=std::floor(p[1]/size), z=std::floor(p[2]/size);
  if (!(std::abs(x)<0x1p62 && std::abs(y)<0x1p62 && std::abs(z)<0x1p62)) return false;
  cell={static_cast<std::int64_t>(x),static_cast<std::int64_t>(y),static_cast<std::int64_t>(z)};
  return true;
}

VoxelCell read_cell(const std::int64_t* cells, std::size_t i) {
  return {cells[3*i],cells[3*i+1],cells[3*i+2]};
}

// Both grids are sorted. An unchanged voxel is usually close to its old
// rank. Narrow the binary search around that rank to avoid cold lookups.
std::int64_t lookup(const std::int64_t* cells, std::size_t count, VoxelCell key, std::size_t hint) {
  std::size_t lo=0, hi=count;
  if (hint<count) {
    const auto c=read_cell(cells,hint);
    if (key==c) return static_cast<std::int64_t>(hint);
    if (c<key) lo=hint+1;
    else hi=hint;
  }
  while (lo<hi) {
    const auto mid=lo+(hi-lo)/2;
    if (read_cell(cells,mid)<key) lo=mid+1;
    else hi=mid;
  }
  return lo<count && read_cell(cells,lo)==key ? static_cast<std::int64_t>(lo) : -1;
}

struct CellHash {
  std::size_t operator()(VoxelCell c) const {
    std::uint64_t x=static_cast<std::uint64_t>(c.x)*0x9e3779b97f4a7c15ULL;
    x^=static_cast<std::uint64_t>(c.y)*0xbf58476d1ce4e5b9ULL;
    x^=static_cast<std::uint64_t>(c.z)*0x94d049bb133111ebULL;
    return x^(x>>29);
  }
};

void select_cpu(const std::vector<HistoryScan>& scans, const std::vector<HistoryLabel>& evidence,
                std::size_t count, double size, DotMode mode, std::size_t capacity,
                std::vector<std::uint32_t>& winners) {
  std::vector<std::uint32_t> tags(count);
  std::size_t start=0;
  for (std::size_t k=0;k<scans.size();++k) {
    std::fill_n(tags.begin()+start,scans[k].count,k);
    start+=scans[k].count;
  }
  for (std::size_t k=0;k<evidence.size();++k) tags[evidence[k].row]=measured_bit|k;
  HistoryWinner pick{tags.data(),evidence.data(),static_cast<std::uint32_t>(count)};
  std::unordered_map<VoxelCell,std::uint32_t,CellHash> best;
  best.reserve(std::min({count,capacity,std::size_t(1000000)}));
  std::vector<double> world;
  start=0;
  for (const auto& scan:scans) {
    world.resize(3*scan.count);
    transform_xyz(scan.xyz,scan.count,scan.pose,mode,true,world.data());
    for (std::size_t j=0;j<scan.count;++j) {
      if (!finite(scan.xyz+3*j)) continue;
      VoxelCell key;
      if (!cell_at(world.data()+3*j,size,key))
        throw std::invalid_argument("corrected geometry exceeds voxel index range");
      const auto row=static_cast<std::uint32_t>(start+j);
      const auto entry=best.emplace(key,row);
      if (!entry.second) entry.first->second=pick(entry.first->second,row);
      if (best.size()>capacity)
        throw std::invalid_argument("corrected map exceeds max_map_voxels="+std::to_string(capacity));
    }
    start+=scan.count;
  }
  std::vector<std::pair<VoxelCell,std::uint32_t>> ordered(best.begin(),best.end());
  std::sort(ordered.begin(),ordered.end(),[](const auto& a,const auto& b){return a.first<b.first;});
  winners.reserve(ordered.size());
  for (const auto& pair:ordered) winners.push_back(pair.second);
}

}  // namespace

HistoryProjection project_history(const std::vector<HistoryScan>& scans,
                                  const std::int64_t* old_cells, std::size_t old_count,
                                  double size, std::size_t capacity, DotMode mode,
                                  double now, double ttl, int workers, HistorySelector selector) {
  if (scans.empty() || scans.size()>=measured_bit || !(size>0.) || !std::isfinite(size) ||
      !capacity || (old_count && !old_cells) || !std::isfinite(now) || !(ttl>=0.) ||
      !std::isfinite(ttl) || (workers!=-1 && workers<1))
    throw std::invalid_argument("invalid scan history configuration");
  std::vector<std::uint32_t> ends;
  std::vector<HistoryLabel> evidence;
  std::size_t count=0;
  for (const auto& scan:scans) {
    if (scan.count>=measured_bit-count || (scan.count && !scan.xyz) ||
        !is_rigid_transform(scan.pose) || !is_rigid_transform(scan.previous) ||
        (scan.measured && (!scan.rows || !scan.labels || !scan.confidence || !scan.stamps)))
      throw std::invalid_argument("invalid archived scan or transform");
    for (std::size_t i=0;i<scan.measured;++i) {
      const auto row=scan.rows[i];
      if (row<0 || static_cast<std::size_t>(row)>=scan.count || (i && scan.rows[i-1]>=row) ||
          !finite(scan.xyz+3*row) || scan.labels[i]<=0 || !std::isfinite(scan.stamps[i]) ||
          !(scan.confidence[i]>=0 && scan.confidence[i]<=1))
        throw std::invalid_argument("invalid archived return evidence");
      if (ttl>0 && now>scan.stamps[i]+ttl) continue;
      evidence.push_back({scan.stamps[i],scan.confidence[i],scan.labels[i],
                          static_cast<std::uint32_t>(count+row)});
    }
    count+=scan.count;
    ends.push_back(static_cast<std::uint32_t>(count));
  }
  std::vector<std::uint32_t> winners;
  if (count && (!selector || !selector(scans,evidence,count,size,mode,capacity,winners)))
    select_cpu(scans,evidence,count,size,mode,capacity,winners);
  const std::size_t n=winners.size();
  HistoryProjection result;
  result.cells.resize(n*3);
  result.xyz.resize(n*3);
  result.captures.resize(n);
  result.labels.resize(n);
  result.confidence.resize(n);
  result.stamps.assign(n,-std::numeric_limits<double>::infinity());
  result.prior.resize(n);
  // Gather only the winners. Look up region support in the *previous*
  // placement of each winning return, including newly separated returns.
  int invalid=0;
#ifdef _OPENMP
  const int threads=workers==-1 ? omp_get_max_threads() : std::min(workers,omp_get_max_threads());
#pragma omp parallel for if(n>16384) num_threads(threads) reduction(|:invalid) schedule(static)
#endif
  for (std::size_t i=0;i<n;++i) {
    const auto index=winners[i];
    const auto k=std::upper_bound(ends.begin(),ends.end(),index)-ends.begin();
    const auto& scan=scans[k];
    const auto row=index-(k ? ends[k-1] : 0);
    const auto* source=scan.xyz+3*row;
    double old[3];
    auto* point=result.xyz.data()+3*i;
    transform_xyz(source,1,scan.pose,mode,false,point);
    transform_xyz(source,1,scan.previous,mode,false,old);
    VoxelCell key, before;
    if (!cell_at(point,size,key) || !cell_at(old,size,before)) {
      invalid=1;
      continue;
    }
    result.prior[i]=lookup(old_cells,old_count,before,i);
    result.cells[3*i]=key.x;
    result.cells[3*i+1]=key.y;
    result.cells[3*i+2]=key.z;
    result.captures[i]=scan.capture;
    if (scan.measured) {
      const auto pos=std::lower_bound(scan.rows,scan.rows+scan.measured,row)-scan.rows;
      if (static_cast<std::size_t>(pos)<scan.measured && scan.rows[pos]==row &&
          !(ttl>0 && now>scan.stamps[pos]+ttl)) {
        result.labels[i]=scan.labels[pos];
        result.confidence[i]=scan.confidence[pos];
        result.stamps[i]=scan.stamps[pos];
      }
    }
  }
  if (invalid) throw std::invalid_argument("corrected geometry exceeds voxel index range");
  for (std::size_t i=1;i<n;++i) {
    if (!(read_cell(result.cells.data(),i-1)<read_cell(result.cells.data(),i)))
      throw std::runtime_error("inconsistent scan projection order");
  }
  const auto& latest=scans.back();
  result.input.assign(latest.count,-1);
  std::vector<double> raw(latest.count*3);
  transform_xyz(latest.xyz,latest.count,latest.pose,mode,true,raw.data());
  for (std::size_t i=0;i<latest.count;++i) {
    if (!finite(latest.xyz+3*i)) continue;
    VoxelCell key;
    if (!cell_at(raw.data()+3*i,size,key) ||
        (result.input[i]=lookup(result.cells.data(),n,key,n))<0)
      throw std::runtime_error("missing latest scan cell in corrected union");
  }
  return result;
}

}  // namespace supermap_kernels
