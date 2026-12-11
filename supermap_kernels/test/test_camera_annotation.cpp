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
  const std::int64_t voxels[]={3,3,1,1,1};
  const std::int32_t classes[]={1,2,4,4,0};
  const float scores[]={.9f,.8f,.2f,.7f,.95f};
  const auto evidence=reduce_voxel_evidence(voxels,classes,scores,5,4);
  if (evidence.voxel!=std::vector<std::int64_t>{1} || evidence.label!=std::vector<std::int32_t>{4} ||
      evidence.confidence!=std::vector<float>{.7f}) return 5;
  const std::int64_t ids[]{0, 1, 3};
  const std::int32_t left[]{5, 1, 8}, right[]{6, 1, 8};
  const float a[]{.5f, .5f, .5f}, b[]{1.f, 0.f, .75f};
  const double old[]{0., 1.5, 0., 0.};
  const auto updates = fuse_camera_evidence({{ids, left, a, 3, 1., 1.f},
                                              {ids, right, b, 3, 2., .5f}}, 4, old);
  if (updates.evidence.voxel != std::vector<std::int64_t>{0, 3} ||
      updates.evidence.label != std::vector<std::int32_t>{5, 8} ||
      updates.evidence.confidence != std::vector<float>{.5f, .75f} ||
      updates.stamps != std::vector<double>{1., 2.} ||
      updates.sources != std::vector<std::uint32_t>{1, 3}) return 6;
  const std::int64_t indices[]{0,1,2,3,4,5}, rows[]{0,0,0,0,0,0};
  const bool visible[]{true,true,true,true,true,false};
  const double depths[]{1.,3.,3.5,4.,10.,3.};
  const double center[]{0.,0.,0.};
  const std::uint64_t top = std::uint64_t{1}<<63, bits[]{top,top,top|1,top,top,top};
  const ProjectionView projection{indices,rows,indices,depths,visible,bits,6};
  const MaskPolicy policy{6,1,0,.15,.25,.5,0.,3};
  const auto masks = camera_mask_evidence(points,indices,6,6,projection,
      {{63,1,.9f,nullptr,std::nullopt},{0,2,.8f,nullptr,std::nullopt}},center,policy);
  if (!masks || masks->evidence.voxel!=std::vector<std::int64_t>{1,3} ||
      masks->evidence.label!=std::vector<std::int32_t>{1,1} || masks->visible[5]) return 7;
  return 0;
}
