#include "supermap_kernels/region_summary.hpp"
#include <vector>
int main() {
  using namespace supermap_kernels;
  const double points[]={2,3,4, -2,5,6, 3,2,1, -20,-20,-20, 5,6,7};
  const std::int32_t regions[]={8,1,8,-1,8},labels[]={2,0,1,0,2};
  auto s=summarize_regions(points,regions,labels,5);
  if(s.ids!=std::vector<std::int32_t>{1,8}||s.counts!=std::vector<std::int64_t>{1,3}||
     s.low!=std::vector<double>{-2,5,6,2,2,1}||s.high!=std::vector<double>{-2,5,6,5,6,7}||
     s.label_pairs!=std::vector<std::int64_t>{0,0,1,1,1,2}||s.label_counts!=std::vector<std::int64_t>{1,1,2}||
     s.label_offsets!=std::vector<std::int64_t>{0,1,3})return 1;
  auto empty=summarize_regions(nullptr,nullptr,nullptr,0);
  return empty.ids.empty()&&empty.label_offsets==std::vector<std::int64_t>{0}?0:2;
}
