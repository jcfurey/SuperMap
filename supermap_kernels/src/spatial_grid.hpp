#pragma once

#include "supermap_kernels/voxel_index.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace supermap_kernels::detail {

using Cell = VoxelCell;
using Index = std::int64_t;

struct CellHash {
  std::size_t operator()(const Cell& c) const noexcept {
    std::uint64_t h = static_cast<std::uint64_t>(c.x) * 0x9E3779B97F4A7C15ull;
    h ^= static_cast<std::uint64_t>(c.y) + 0x7F4A7C159E3779B9ull + (h << 6) + (h >> 2);
    h ^= static_cast<std::uint64_t>(c.z) + 0x94D049BB133111EBull + (h << 6) + (h >> 2);
    h ^= h >> 31;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    return static_cast<std::size_t>(h);
  }
};

// Points bucketed into cubic cells slightly larger than the search radius, so
// every point within the radius of a query lies in the query's cell or one of
// its 26 neighbours. Points are stored cell by cell for sequential scans.
class Grid {
 public:
  struct Group { Cell cell; std::size_t begin,end; };
  Grid(const double* points, Index n, double radius, bool store_groups=false, bool host_queries=true) : cell_size_(radius * (1.0 + 1e-6)) {
    if (!(radius > 0) || !std::isfinite(radius)) throw std::invalid_argument("radius must be finite and positive");
    std::vector<std::pair<Cell, Index>> keyed(static_cast<std::size_t>(n));
    for (Index i = 0; i < n; ++i) keyed[i] = {cell_of(points + 3 * i), i};
    std::sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) {
      return a.first == b.first ? a.second < b.second : a.first < b.first;
    });
    index_.resize(keyed.size());
    if (host_queries) {
      coords_.resize(3 * keyed.size());
      ranges_.reserve(keyed.size() / 4 + 1);
    }
    std::size_t start = 0;
    for (std::size_t i = 0; i < keyed.size(); ++i) {
      const Index source = keyed[i].second;
      index_[i] = source;
      if (host_queries) for (int d = 0; d < 3; ++d) coords_[3 * i + d] = points[3 * source + d];
      if (i + 1 == keyed.size() || !(keyed[i + 1].first == keyed[i].first)) {
        if (host_queries) ranges_.emplace(keyed[i].first, std::make_pair(start, i + 1));
        if (store_groups) groups_.push_back({keyed[i].first,start,i+1});
        start = i + 1;
      }
    }
  }

  Cell cell_of(const double* p) const {
    return {static_cast<std::int64_t>(std::floor(p[0] / cell_size_)),
            static_cast<std::int64_t>(std::floor(p[1] / cell_size_)),
            static_cast<std::int64_t>(std::floor(p[2] / cell_size_))};
  }

  // Storage ranges of the 27 cells around ``cell`` that hold points.
  void neighbourhood(const Cell& cell, std::vector<std::pair<std::size_t, std::size_t>>& out) const {
    out.clear();
    for (std::int64_t dx = -1; dx <= 1; ++dx)
      for (std::int64_t dy = -1; dy <= 1; ++dy)
        for (std::int64_t dz = -1; dz <= 1; ++dz) {
          auto it = ranges_.find({cell.x + dx, cell.y + dy, cell.z + dz});
          if (it != ranges_.end()) out.push_back(it->second);
        }
  }

  const double* coords(std::size_t slot) const { return coords_.data() + 3 * slot; }
  Index point_index(std::size_t slot) const { return index_[slot]; }
  const std::vector<Group>& groups() const { return groups_; }
  const std::vector<Index>& indices() const { return index_; }

 private:
  double cell_size_;
  std::vector<Index> index_;
  std::vector<double> coords_;
  std::vector<Group> groups_;
  std::unordered_map<Cell, std::pair<std::size_t, std::size_t>, CellHash> ranges_;
};


}  // namespace supermap_kernels::detail
