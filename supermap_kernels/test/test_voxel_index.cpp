#include "supermap_kernels/voxel_index.hpp"
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
  using namespace supermap_kernels;
  const double xyz[]={1.2,0,0, -.1,0,0, 1.9,0,0, 2.,0,0, std::numeric_limits<double>::quiet_NaN(),0,0};
  const std::int64_t cells[]={-2,0,0, 1,0,0, 3,0,0};
  const double points[]={-1.2,0,0,1.4,0,0,3.1,0,0};
  auto r=prepare_voxel_scan(xyz,5,cells,points,3,1.,true,5);
  if (r.cells!=std::vector<std::int64_t>{-2,0,0,-1,0,0,1,0,0,2,0,0,3,0,0} ||
      r.input_map!=std::vector<std::int64_t>{2,1,2,3,-1} ||
      r.old_index!=std::vector<std::int64_t>{0,1,2} || r.new_index!=std::vector<std::int64_t>{0,2,4} ||
      r.current_map!=std::vector<std::int64_t>{1,2,3} || r.points[6]!=1.2) return 1;
  auto s=prepare_voxel_scan(xyz,5,cells,points,3,1.,false,3);
  if (s.cells!=std::vector<std::int64_t>{-1,0,0,1,0,0,2,0,0} ||
      s.input_map!=std::vector<std::int64_t>{1,0,1,2,-1} || s.old_index!=std::vector<std::int64_t>{1} ||
      s.new_index!=std::vector<std::int64_t>{1}) return 2;
  auto m=match_voxel_cells(cells,3,s.cells.data(),3);
  if (m.old_index!=s.old_index || m.new_index!=s.new_index) return 3;
  try {prepare_voxel_scan(xyz,5,cells,points,3,1.,true,4);return 4;} catch(const std::invalid_argument&) {}
  const double wide[]={1048576.1,0.,0.,-1048577.2,0.,0.,1048576.9,0.,0.};
  auto w=prepare_voxel_scan(wide,3,nullptr,nullptr,0,1.,false,2);
  if (w.cells!=std::vector<std::int64_t>{-1048578,0,0,1048576,0,0} ||
      w.input_map!=std::vector<std::int64_t>{1,0,1} || w.points[3]!=1048576.1) return 5;
  const float score[]{.9f, .5f, .9f};
  const double stamp[]{2., 1., 3.};
  const double input[]{1048576., 0., 0., -1048578., 0., 0., 0., 0., 0.};
  auto corrected=rebin_corrected_voxels(wide,score,stamp,3,input,3,1.);
  if (corrected.cells!=w.cells || corrected.winners!=std::vector<std::int64_t>{1,2} ||
      corrected.input_map!=std::vector<std::int64_t>{1,0,-1}) return 6;
  return 0;
}
