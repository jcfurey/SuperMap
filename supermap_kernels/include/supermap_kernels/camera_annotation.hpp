#pragma once

#include "supermap_kernels/pinhole_projection.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace supermap_kernels {

// Original point indices, calibrated integer pixels and optical depth. Nearest
// is the pre-footprint depth at that pixel, shared with other consumers. The
// visible flag applies SuperMap's additional footprint and depth tolerance.
struct CameraProjection {
  std::vector<std::int64_t> index, v, u;
  std::vector<double> depth, nearest;
  std::vector<std::uint8_t> visible;
  // Optional packed per-return mask membership. Bit d refers to detection d.
  std::vector<std::uint64_t> mask_bits;
  bool has_mask_bits = false;
};

// Only nonnegative input_map entries participate. Optional measured camera
// depth is applied by the caller (it is a separate sensor observation).
CameraProjection project_annotation_cpu(const double* xyz, const std::int64_t* input_map,
                                        std::size_t points, const PinholeCamera& camera,
                                        double radius_m, std::int64_t max_px,
                                        double tolerance, double gap_m);

// Unique, sorted voxel evidence after per-detection policy. Conflicting
// classes in a voxel are discarded, agreeing scores reduce by maximum.
struct VoxelEvidence {
  std::vector<std::int64_t> voxel;
  std::vector<std::int32_t> label;
  std::vector<float> confidence;
};
VoxelEvidence reduce_voxel_evidence(const std::int64_t* map_index, const std::int32_t* labels,
                                    const float* scores, std::size_t points, std::size_t voxels);

struct ProjectionView {
  const std::int64_t *index, *v, *u;
  const double* depth;
  const bool* visible;
  const std::uint64_t* membership;  // optional CUDA membership before visibility
  std::size_t count;
};

struct MaskDetection {
  std::size_t bit;
  std::int32_t label;
  float score;
  const std::uint8_t* mask;  // row-major bytes when membership is absent
  std::optional<std::array<std::int64_t,4>> ground_bounds;  // y0,y1,x0,x1
};

struct MaskPolicy {
  std::int64_t width, height, margin;
  double clearance, max_slope, gap, gap_ratio;
  std::size_t minimum;
};

struct MaskEvidence {
  VoxelEvidence evidence;
  std::vector<std::uint8_t> visible;
};

// Select visible direct evidence by ground and foreground depth layer,
// reject conflicting classes at both point and voxel level. An unsupported
// ground-grid coordinate defers the entire frame to the caller.
std::optional<MaskEvidence> camera_mask_evidence(const double* world, const std::int64_t* mapping,
    std::size_t points, std::size_t voxels, const ProjectionView& view,
    const std::vector<MaskDetection>& detections, const double* center, const MaskPolicy& policy);

struct CameraObservation {
  const std::int64_t* voxels;
  const std::int32_t* labels;
  const float* confidence;
  std::size_t count;
  double stamp;
  float reliability;
};

struct CameraUpdates {
  VoxelEvidence evidence;
  std::vector<double> stamps;
  std::vector<std::uint32_t> sources;
};

// Merge sorted one-vote-per-voxel camera streams. Each emitted row can
// replace retained evidence. No caller storage is mutated during voting.
CameraUpdates fuse_camera_evidence(const std::vector<CameraObservation>& cameras,
                                   std::size_t voxels, const double* previous_stamps = nullptr);

// Four-view weighted voting, matching the reference's float32 camera-order
// summation and strict-greater tie rule. The caller owns output storage.
void vote_camera_labels_cpu(const std::int32_t* labels, const float* weights,
                            std::size_t cameras, std::size_t points, std::int32_t unknown,
                            std::int32_t* winner, float* best, std::uint32_t* sources);

}  // namespace supermap_kernels
