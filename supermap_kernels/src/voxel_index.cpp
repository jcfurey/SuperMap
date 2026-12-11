#include "supermap_kernels/voxel_index.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace supermap_kernels {
namespace {

constexpr std::int64_t offset=std::int64_t{1}<<20;
constexpr std::uint64_t mask=(std::uint64_t{1}<<21)-1;
constexpr double index_limit=4611686018427387904.;  // 2^62, same as Python

VoxelCell cell_at(const std::int64_t* cells,std::size_t i) {
  return {cells[3*i],cells[3*i+1],cells[3*i+2]};
}
void validate_cells(const std::int64_t* cells,std::size_t count) {
  if ((count && !cells) || count>std::numeric_limits<std::size_t>::max()/(3*sizeof(std::int64_t)))
    throw std::invalid_argument("invalid voxel cell array");
  for (std::size_t i=1;i<count;++i)
    if (!(cell_at(cells,i-1)<cell_at(cells,i))) throw std::invalid_argument("voxel cells must be sorted and unique");
}
bool packable(VoxelCell c) {
  return c.x>=-offset && c.x<offset && c.y>=-offset && c.y<offset && c.z>=-offset && c.z<offset;
}
std::uint64_t pack(VoxelCell c) {
  return (static_cast<std::uint64_t>(c.x+offset)<<42)|(static_cast<std::uint64_t>(c.y+offset)<<21)|
          static_cast<std::uint64_t>(c.z+offset);
}
VoxelCell unpack(std::uint64_t key) {
  return {static_cast<std::int64_t>(key>>42)-offset,static_cast<std::int64_t>((key>>21)&mask)-offset,
          static_cast<std::int64_t>(key&mask)-offset};
}
struct PackedEntry { std::uint64_t key; std::int64_t index; };
struct WideEntry { VoxelCell cell; std::int64_t index; };

// Stable LSD radix sorting retains first observation order for equal keys.
// Smaller or already ordered scans avoid the temporary radix buffer.
void sort_packed(std::vector<PackedEntry>& values) {
  if (std::is_sorted(values.begin(),values.end(),[](const auto& a,const auto& b){return a.key<b.key;})) return;
  if (values.size()<1024) {
    std::sort(values.begin(),values.end(),[](const auto& a,const auto& b){return a.key==b.key?a.index<b.index:a.key<b.key;});
    return;
  }
  std::vector<PackedEntry> scratch(values.size());
  constexpr unsigned bits=11, buckets=1u<<bits;
  constexpr std::uint64_t digit_mask=buckets-1;
  // Skip constant high/low digits rather than copy the entire scan for them.
  std::uint64_t varying=0;
  for (const auto& entry:values) varying|=entry.key^values.front().key;
  for (unsigned shift=0;shift<63;shift+=bits) {
    if (((varying>>shift)&digit_mask)==0) continue;
    std::array<std::size_t,buckets> count{};
    for (const auto& entry:values) ++count[(entry.key>>shift)&digit_mask];
    std::size_t prior=0;
    for (auto& n:count) {const auto c=n;n=prior;prior+=c;}
    for (const auto& entry:values) scratch[count[(entry.key>>shift)&digit_mask]++]=entry;
    values.swap(scratch);
  }
}

struct CurrentCells {
  std::vector<VoxelCell> cells;
  std::vector<std::int64_t> first, input;
};
CurrentCells quantize(const double* world,std::size_t count,double size) {
  CurrentCells result;
  result.input.assign(count,-1);
  std::vector<PackedEntry> packed;
  std::vector<WideEntry> wide;
  bool use_wide=false;
  packed.reserve(count);
  for (std::size_t i=0;i<count;++i) {
    const auto* p=world+3*i;
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) continue;
    const double x=std::floor(p[0]/size),y=std::floor(p[1]/size),z=std::floor(p[2]/size);
    if (!(std::abs(x)<index_limit && std::abs(y)<index_limit && std::abs(z)<index_limit))
      throw std::invalid_argument("cloud coordinates exceed voxel index range");
    const VoxelCell cell{static_cast<std::int64_t>(x),static_cast<std::int64_t>(y),static_cast<std::int64_t>(z)};
    if (!use_wide && !packable(cell)) {
      use_wide=true;wide.reserve(count);
      for (const auto& entry:packed) wide.push_back({unpack(entry.key),entry.index});
      std::vector<PackedEntry>().swap(packed);
    }
    if (use_wide) wide.push_back({cell,static_cast<std::int64_t>(i)});
    else packed.push_back({pack(cell),static_cast<std::int64_t>(i)});
  }
  const auto possible=use_wide?wide.size():packed.size();
  result.cells.reserve(possible);result.first.reserve(possible);
  const auto insert=[&](VoxelCell cell,std::int64_t index) {
    if (result.cells.empty() || !(result.cells.back()==cell)) {
      result.cells.push_back(cell);result.first.push_back(index);
    }
    result.input[index]=static_cast<std::int64_t>(result.cells.size()-1);
  };
  if (use_wide) {
    std::sort(wide.begin(),wide.end(),[](const auto& a,const auto& b){return a.cell==b.cell?a.index<b.index:a.cell<b.cell;});
    for (const auto& entry:wide) insert(entry.cell,entry.index);
  } else {
    sort_packed(packed);
    for (const auto& entry:packed) insert(unpack(entry.key),entry.index);
  }
  return result;
}

// Count exact union only when the upper-bound capacity check is inconclusive.
std::size_t union_count(const std::int64_t* old,std::size_t n,const std::vector<VoxelCell>& current) {
  std::size_t i=0,j=0,total=0;
  while (i<n && j<current.size()) {
    const auto a=cell_at(old,i),b=current[j];
    if (a<b) ++i;
    else if (b<a) ++j;
    else {++i;++j;}
    ++total;
  }
  return total+(n-i)+(current.size()-j);
}

}  // namespace

CellMatches match_voxel_cells(const std::int64_t* old_cells,std::size_t old_count,
                              const std::int64_t* new_cells,std::size_t new_count) {
  validate_cells(old_cells,old_count);validate_cells(new_cells,new_count);
  CellMatches result;
  result.old_index.reserve(std::min(old_count,new_count));result.new_index.reserve(std::min(old_count,new_count));
  std::size_t i=0,j=0;
  while (i<old_count && j<new_count) {
    const auto a=cell_at(old_cells,i),b=cell_at(new_cells,j);
    if (a<b) ++i;
    else if (b<a) ++j;
    else {result.old_index.push_back(i++);result.new_index.push_back(j++);}
  }
  return result;
}

VoxelScan prepare_voxel_scan(const double* world,std::size_t count,
                             const std::int64_t* old_cells,const double* old_points,std::size_t old_count,
                             double voxel_size,bool accumulate,std::size_t capacity) {
  const auto max=std::numeric_limits<std::size_t>::max();
  if ((count && !world) || (old_count && !old_points) || count>max/(3*sizeof(double)) ||
      !(voxel_size>0) || !std::isfinite(voxel_size)) throw std::invalid_argument("invalid voxel scan input");
  validate_cells(old_cells,old_count);
  auto current=quantize(world,count,voxel_size);
  const auto n=current.cells.size();
  if (old_count>max-n) throw std::invalid_argument("voxel union size overflow");
  auto total=accumulate?old_count+n:n;
  if (accumulate && total>capacity) total=union_count(old_cells,old_count,current.cells);
  if (total>capacity) throw std::invalid_argument("map needs "+std::to_string(total)+" voxels; max_map_voxels="+
      std::to_string(capacity)+"; no points were silently cropped");
  if (total>max/(3*sizeof(double))) throw std::invalid_argument("voxel map size overflow");
  VoxelScan result;
  result.cells.reserve(3*total);result.points.reserve(3*total);
  result.old_index.reserve(std::min(old_count,total));result.new_index.reserve(std::min(old_count,total));
  result.current_map.reserve(n);
  const auto append=[&](VoxelCell c,const double* point) {
    result.cells.insert(result.cells.end(),{c.x,c.y,c.z});
    result.points.insert(result.points.end(),point,point+3);
  };
  std::size_t i=0,j=0;
  while (j<n || (accumulate && i<old_count)) {
    const auto map_index=static_cast<std::int64_t>(result.cells.size()/3);
    if (i<old_count && (j==n || cell_at(old_cells,i)<current.cells[j])) {
      if (accumulate) {
        append(cell_at(old_cells,i),old_points+3*i);
        result.old_index.push_back(i);result.new_index.push_back(map_index);
      }
      ++i;continue;
    }
    if (i<old_count && cell_at(old_cells,i)==current.cells[j]) {
      result.old_index.push_back(i++);result.new_index.push_back(map_index);
    }
    append(current.cells[j],world+3*current.first[j]);
    result.current_map.push_back(map_index);++j;
  }
  result.input_map=std::move(current.input);
  for (auto& index:result.input_map) if (index>=0) index=result.current_map[index];
  return result;
}

CorrectedVoxels rebin_corrected_voxels(const double* points, const float* confidence,
                                       const double* stamps, std::size_t n,
                                       const double* input, std::size_t count, double voxel_size) {
  constexpr auto limit = std::numeric_limits<std::size_t>::max()/(3*sizeof(double));
  if ((n && (!points || !confidence || !stamps)) || (count && !input) || n > limit || count > limit ||
      !(voxel_size > 0.) || !std::isfinite(voxel_size)) {
    throw std::invalid_argument("invalid voxel correction inputs");
  }
  auto map = quantize(points, n, voxel_size);
  CorrectedVoxels out;
  out.winners = std::move(map.first);
  for (std::size_t i = 0; i < n; ++i) {
    const auto cell = map.input[i];
    if (cell < 0) throw std::invalid_argument("corrected geometry exceeds voxel index range");
    if (!std::isfinite(confidence[i]) || std::isnan(stamps[i])) {
      throw std::invalid_argument("invalid corrected voxel evidence");
    }
    auto& j = out.winners[cell];
    if (confidence[i] > confidence[j] ||
        (confidence[i] == confidence[j] && stamps[i] > stamps[j])) j = static_cast<std::int64_t>(i);
  }
  out.cells.reserve(3*map.cells.size());
  for (auto c : map.cells) out.cells.insert(out.cells.end(), {c.x,c.y,c.z});
  // A corrected raw return need not coincide with any surviving map
  // representative. Preserve -1 for these returns and for invalid rows.
  auto raw = quantize(input, count, voxel_size);
  std::size_t j = 0;
  for (std::size_t i = 0; i < raw.cells.size(); ++i) {
    while (j < map.cells.size() && map.cells[j] < raw.cells[i]) ++j;
    raw.first[i] = j < map.cells.size() && map.cells[j] == raw.cells[i]
        ? static_cast<std::int64_t>(j) : -1;
  }
  out.input_map = std::move(raw.input);
  for (auto& index : out.input_map) if (index >= 0) index = raw.first[index];
  return out;
}

}  // namespace supermap_kernels
