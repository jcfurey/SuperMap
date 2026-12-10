#include "supermap_kernels/camera_annotation.hpp"

#include <array>
#include <vector>

int main() {
  using namespace supermap_kernels;
  PinholeCamera camera{{1,0,0,0,1,0,0,0,1},{0,0,0},2,2,4,4,9,9};
  const double points[] = {0,0,1, 0,0,2, 1,0,2, -1,0,2, 0,0,-1, 4,0,2};
  const std::int64_t map[] = {0,0,1,-1,2,3};
  const auto p = project_annotation_cpu(points,map,6,camera,.5,8,.05,.3);
  if (p.index != std::vector<std::int64_t>{0,1,2,5} || p.u != std::vector<std::int64_t>{4,4,5,8} ||
      p.depth != std::vector<double>{1,2,2,2} || p.nearest != std::vector<double>{1,1,2,2} ||
      p.visible != std::vector<std::uint8_t>{1,0,0,1}) return 1;
  const auto no_splat = project_annotation_cpu(points,map,6,camera,0,8,.05,.3);
  if (no_splat.visible != std::vector<std::uint8_t>{1,0,1,1}) return 2;
  const auto empty = project_annotation_cpu(nullptr,nullptr,0,camera,.5,8,.05,.3);
  if (!empty.index.empty() || !empty.visible.empty()) return 3;
  // Exact tie goes to the first camera, and agreeing source bits remain set.
  const std::int32_t labels[] = {1,-1,5, 2,1,5, 3,4,9};
  const float weights[] = {.5f,1.f,.25f, .5f,.5f,.75f, .5f,0.f,1.f};
  std::array<std::int32_t,3> winner;
  std::array<float,3> best;
  std::array<std::uint32_t,3> sources;
  vote_camera_labels_cpu(labels,weights,3,3,-1,winner.data(),best.data(),sources.data());
  if (winner != std::array<std::int32_t,3>{1,1,5} || best != std::array<float,3>{.5f,.5f,1.f} ||
      sources != std::array<std::uint32_t,3>{1,2,3}) return 4;
  return 0;
}
