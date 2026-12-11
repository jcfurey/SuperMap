#pragma once

#include <cstddef>
#include <vector>

namespace supermap_kernels {

struct SceneLimits {
  double radius;
  double z_tolerance;
  double iou_threshold;
  double beside_distance;
  double footprint_fraction;
};

struct ScenePair {
  std::size_t first, second;
  bool on_first, on_second;  // first on second, second on first
  bool beside;
  // A caller using a different norm (e.g. BLAS) may need to recheck
  // just this distance. All other predicates have already been applied.
  bool distance_boundary;
};

// Input is a row-major array of [xmin, ymin, zmin, xmax, ymax, zmax].
// Output pairs refer to rows, ordered lexicographically. A pair with no
// relation is omitted unless it is at a horizontal distance boundary.
std::vector<ScenePair> scene_relations(const double* boxes, const bool* supports,
                                       std::size_t n, const SceneLimits& limits);

}  // namespace supermap_kernels
