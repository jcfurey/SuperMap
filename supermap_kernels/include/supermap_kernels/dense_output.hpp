#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace supermap_kernels {

struct VoxelLabels {
  const std::int32_t* regions;
  const std::int32_t* semantic;
  const float* confidence;
  const double* stamp;
  std::size_t n;
};

struct RegisteredLabels {
  std::vector<std::int32_t> regions, semantic;
  std::vector<float> confidence;
  std::vector<double> stamp;
  std::int64_t next_region;
};

// Match only identical registered cells. Current nonzero labels always
// win. The current region input consists of compact component indices.
RegisteredLabels reconcile_registered(const std::int64_t* previous_cells, const VoxelLabels& previous,
    const std::int64_t* cells, const VoxelLabels& current, const std::int32_t* vocabulary,
    std::size_t vocabulary_size, std::int64_t next_region, double stamp, double ttl);

struct DenseLabels {
  std::vector<std::int32_t> semantic;
  std::vector<float> confidence;
  std::vector<std::uint8_t> source;  // 0 unknown, 1 direct, 2 propagated
};

struct DenseOutput {
  DenseLabels voxels, input;
  std::vector<std::uint8_t> valid;
  std::vector<std::int32_t> regions;
  std::size_t valid_count=0, region_count=0, visible_count=0, direct=0, retained=0, propagated=0;
};

// Build publication arrays from immutable direct evidence. input_map
// preserves duplicate returns and uses -1 for missing measurements.
DenseOutput dense_output(const double* xyz, const VoxelLabels& labels, const std::int64_t* input_map,
                         const bool* visible, std::size_t n, std::optional<double> camera_stamp,
                         double radius, int workers);

}  // namespace supermap_kernels
