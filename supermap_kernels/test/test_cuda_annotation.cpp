#include "supermap_kernels/cuda_annotation.hpp"
#include "supermap_kernels/cuda_projection.hpp"

#include <array>
#include <limits>
#include <vector>

int main() {
  using namespace supermap_kernels;
  if (!cuda_projection_available()) return 77;
  CudaAnnotationWorkspace gpu;
  const PinholeCamera cameras[] = {
    {{1,0,0,0,1,0,0,0,1},{0,0,0},2,2,4,4,9,9},
    {{1,0,0,0,1,0,0,0,1},{.2,0,0},4,3,5,4,11,8}
  };
  const double points[] = {0,0,1, 0,0,2, 1,0,2, -1,0,2, 0,0,-1, 4,0,2,
                           std::numeric_limits<double>::quiet_NaN(),0,1};
  const std::int64_t map[] = {0,0,1,-1,2,3,4};
  for (auto count : {1,2,1,2}) {
    auto actual=gpu.project(points,map,7,cameras,count,.5,8,.05,.3);
    if (actual.size()!=static_cast<std::size_t>(count)) return 1;
    std::size_t n=0;
    for (int c=0;c<count;++c) {
      const auto expected=project_annotation_cpu(points,map,7,cameras[c],.5,8,.05,.3);
      const auto& a=actual[c];
      if (a.index!=expected.index || a.u!=expected.u || a.v!=expected.v || a.depth!=expected.depth ||
          a.nearest!=expected.nearest || a.visible!=expected.visible) return 2;
      n+=a.index.size();
    }
    if (gpu.last_timing().projected_points!=n) return 3;
  }
  auto empty=gpu.project(nullptr,nullptr,0,cameras,2,.5,8,.05,.3);
  if (empty.size()!=2 || !empty[0].index.empty() || !empty[1].index.empty()) return 4;
  // Full mask and empty mask preserve detection bit position, but only
  // footprint-visible samples have membership. The other camera falls back.
  const PackedCameraMasks masks[] = {{{0,81},{0,0,1}}, {}};
  auto associated=gpu.project_with_masks(points,map,7,cameras,2,.5,8,.05,.3,masks);
  if (!associated[0].has_mask_bits || associated[1].has_mask_bits) return 5;
  for (std::size_t i=0;i<associated[0].index.size();++i)
    if (associated[0].mask_bits[i]!=(associated[0].visible[i]?2u:0u)) return 6;
  if (gpu.last_timing().mask_upload_bytes==0 || gpu.last_timing().masks!=2) return 7;
  return 0;
}
