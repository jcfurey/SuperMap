#include "supermap_kernels/dense_output.hpp"
#include <cmath>
#include <stdexcept>

int main() {
  using namespace supermap_kernels;
  const double xyz[]{-1.,0.,0., 0.,0.,0., 1.,0.,0., .01,0.,0., 0.,1.7,0.};
  const std::int32_t regions[]{7,7,7,2147483647,7}, semantic[]{2,0,1,3,0};
  const float confidence[]{.5f,0.f,1.f,1.f,0.f};
  const double stamps[]{1.,0.,2.,2.,0.};
  const VoxelLabels labels{regions,semantic,confidence,stamps,5};
  const std::int64_t input[]{1,-1,1,3,4};
  const bool visible[]{true,false,true,true,false};
  const auto out = dense_output(xyz,labels,input,visible,5,2.,1.75,1);
  if (out.input.semantic!=std::vector<std::int32_t>{2,0,2,3,0} || out.input.confidence[0]!=float(3./14.)) return 1;
  if (out.valid_count!=4 || out.region_count!=2 || out.visible_count!=3 || out.direct!=3 ||
      out.retained!=1 || out.propagated!=1 || out.regions[1]!=-1 || out.input.source[0]!=2) return 2;
  const std::int64_t invalid[]{5};
  try {
    dense_output(xyz,labels,invalid,visible,1,std::nullopt,0.,1);
    return 3;
  } catch (const std::out_of_range&) {}
  const std::int64_t cells[]{-1,0,0, 3,0,0};
  const std::int32_t components[]{0,1}, old_regions[]{9,8}, current_ids[]{0,1}, old_ids[]{2,3};
  const std::int32_t vocabulary[]{0,4};
  const VoxelLabels prior{old_regions,old_ids,confidence,stamps,2};
  const VoxelLabels current{components,current_ids,confidence,stamps,2};
  const auto at = reconcile_registered(cells,prior,cells,current,vocabulary,2,10,1.1,.1);
  if (at.semantic!=std::vector<std::int32_t>{2,4} ||
      at.regions!=std::vector<std::int32_t>{9,8} || at.next_region!=10) return 4;
  const auto late = reconcile_registered(cells,prior,cells,current,vocabulary,2,10,std::nextafter(1.1,2.),.1);
  if (late.semantic!=std::vector<std::int32_t>{0,4}) return 5;
  return 0;
}
