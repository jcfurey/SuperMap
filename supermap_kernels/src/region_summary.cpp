#include "supermap_kernels/region_summary.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace supermap_kernels {
namespace {
struct Aggregate {
  std::int64_t count=0;
  std::array<double,3> low{},high{};
  std::unordered_map<std::int32_t,std::int64_t> labels;
};
double min_value(double a,double b){return std::isnan(a)?a:(a<b?a:b);}
double max_value(double a,double b){return std::isnan(a)?a:(a>b?a:b);}
}
RegionSummary summarize_regions(const double* points,const std::int32_t* regions,
                                const std::int32_t* labels,std::size_t n) {
  if(n&&(!points||!regions||!labels))throw std::invalid_argument("invalid region summary arrays");
  std::unordered_map<std::int32_t,Aggregate> aggregate;
  for(std::size_t i=0;i<n;++i) {
    const auto region=regions[i];if(region<0)continue;
    auto& a=aggregate[region];const auto* p=points+3*i;
    if(!a.count){std::copy_n(p,3,a.low.begin());a.high=a.low;}
    else for(int d=0;d<3;++d){a.low[d]=min_value(a.low[d],p[d]);a.high[d]=max_value(a.high[d],p[d]);}
    ++a.count;++a.labels[labels[i]];
  }
  RegionSummary result;result.ids.reserve(aggregate.size());
  for(const auto& kv:aggregate)result.ids.push_back(kv.first);
  std::sort(result.ids.begin(),result.ids.end());
  result.label_offsets.push_back(0);
  std::vector<std::pair<std::int32_t,std::int64_t>> histogram;
  for(std::size_t i=0;i<result.ids.size();++i) {
    const auto& a=aggregate.at(result.ids[i]);result.counts.push_back(a.count);
    result.low.insert(result.low.end(),a.low.begin(),a.low.end());
    result.high.insert(result.high.end(),a.high.begin(),a.high.end());
    histogram.assign(a.labels.begin(),a.labels.end());std::sort(histogram.begin(),histogram.end());
    for(const auto& kv:histogram){
      result.label_pairs.push_back(static_cast<std::int64_t>(i));result.label_pairs.push_back(kv.first);
      result.label_counts.push_back(kv.second);
    }
    result.label_offsets.push_back(static_cast<std::int64_t>(result.label_counts.size()));
  }
  return result;
}
}  // namespace supermap_kernels
