#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace supermap_kernels {

// POD sorted-cell representation; lexicographic order is part of the map's
// deterministic representative, stable-region and point-output contract.
struct VoxelCell {
  std::int64_t x,y,z;
  bool operator==(const VoxelCell& b) const { return x==b.x && y==b.y && z==b.z; }
  bool operator<(const VoxelCell& b) const { return x!=b.x ? x<b.x : y!=b.y ? y<b.y : z<b.z; }
};

struct CellMatches {
  std::vector<std::int64_t> old_index,new_index;
};

// Both inputs are sorted unique Nx3 int64 cells. Linear merge, original
// indices in ascending order; supports the full signed voxel range.
CellMatches match_voxel_cells(const std::int64_t* old_cells,std::size_t old_count,
                              const std::int64_t* new_cells,std::size_t new_count);

struct VoxelScan {
  std::vector<std::int64_t> cells;
  std::vector<double> points;
  std::vector<std::int64_t> old_index,new_index,current_map,input_map;
};

// Quantize world coordinates, keep the first finite input return in each
// occupied voxel, and merge with sorted old cells (scan mode) or replace
// them (snapshot mode). Current representatives replace any matching old
// representative. Returns original point-to-map indices (-1 invalid) and
// retained old/current map matches. All caller storage is read-only and
// validation/capacity failure cannot partially mutate existing map state.
VoxelScan prepare_voxel_scan(const double* world,std::size_t count,
                             const std::int64_t* old_cells,const double* old_points,std::size_t old_count,
                             double voxel_size,bool accumulate,std::size_t capacity);

struct CorrectedVoxels {
  std::vector<std::int64_t> cells, winners, input_map;
};

// Resolve moved representatives by descending confidence, then newest
// stamp, then original input order. Each winner identifies a complete
// aligned record, including its semantic ID and originating capture.
CorrectedVoxels rebin_corrected_voxels(const double* points, const float* confidence,
                                       const double* stamps, std::size_t n,
                                       const double* input, std::size_t count, double voxel_size);

}  // namespace supermap_kernels
