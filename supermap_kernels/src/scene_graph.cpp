#include "supermap_kernels/scene_graph.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace supermap_kernels {
namespace {
double gap(const double* a, const double* b, int axis) {
  return std::max({0., a[axis] - b[axis+3], b[axis] - a[axis+3]});
}
double area(const double* a) {
  return std::max(0., a[3]-a[0]) * std::max(0., a[4]-a[1]);
}
double intersection(const double* a, const double* b, int axis) {
  return std::max(0., std::min(a[axis+3], b[axis+3]) - std::max(a[axis], b[axis]));
}
}  // namespace

std::vector<ScenePair> scene_relations(const double* boxes, const bool* supports,
                                       std::size_t n, const SceneLimits& limits) {
  std::vector<ScenePair> pairs;
  if (n<2 || !(limits.radius>=0)) return pairs;
  // Sweep on the axis with the widest distribution of lower bounds.
  // A centroid-radius search can round away touching pairs. Here the
  // broad and narrow tests subtract precisely the same endpoints.
  int axis = 0;
  double span = 0;
  for (int k=0; k<3; ++k) {
    double lo = boxes[k], hi = lo;
    for (std::size_t i=0; i<n; ++i) {
      const double value = boxes[6*i+k];
      if (!std::isfinite(value) || !std::isfinite(boxes[6*i+k+3])) {
        throw std::invalid_argument("scene boxes must be finite");
      }
      lo = std::min(lo, value);
      hi = std::max(hi, value);
    }
    if (hi-lo > span) {
      span = hi-lo;
      axis = k;
    }
  }
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::sort(order.begin(), order.end(), [&](auto i, auto j) {
    return boxes[6*i+axis] < boxes[6*j+axis];
  });
  for (std::size_t left=0; left<n; ++left) {
    const double end = boxes[6*order[left]+axis+3];
    for (std::size_t right=left+1; right<n; ++right) {
      if (boxes[6*order[right]+axis] - end > limits.radius) break;
      const auto i = std::min(order[left],order[right]), j = std::max(order[left],order[right]);
      const auto* a = boxes + 6*i;
      const auto* b = boxes + 6*j;
      const double x = gap(a,b,0), y = gap(a,b,1), z = gap(a,b,2);
      if (std::sqrt(x*x+y*y+z*z) > limits.radius) continue;
      const double overlap = intersection(a,b,0)*intersection(a,b,1);
      const double area_a = area(a), area_b = area(b);
      const double total = area_a + area_b - overlap;
      const double iou = total>0 ? overlap/total : 0;
      const auto over = [&](double footprint) {
        return iou > limits.iou_threshold || (limits.footprint_fraction > 0 && footprint > 0 &&
                                               overlap/footprint >= limits.footprint_fraction);
      };
      const bool on_a = supports[j] && std::abs(a[2]-b[5]) <= limits.z_tolerance && over(area_a);
      const bool on_b = supports[i] && std::abs(b[2]-a[5]) <= limits.z_tolerance && over(area_b);
      if (on_a || on_b) {
        pairs.push_back({i,j,on_a,on_b,false,false});
      } else if (std::abs(a[2]-b[2]) <= limits.z_tolerance && iou <= limits.iou_threshold) {
        const double dx = (a[0]+a[3])*0.5 - (b[0]+b[3])*0.5;
        const double dy = (a[1]+a[4])*0.5 - (b[1]+b[4])*0.5;
        const double d = std::sqrt(dx*dx + dy*dy);
        const double limit = limits.beside_distance;
        const bool boundary = std::abs(d-limit) <= 1.e-9 * std::max(std::abs(limit),1.);
        if (d<=limit || boundary) pairs.push_back({i,j,false,false,d<=limit,boundary});
      }
    }
  }
  std::sort(pairs.begin(), pairs.end(), [](const ScenePair& a, const ScenePair& b) {
    return std::tie(a.first,a.second) < std::tie(b.first,b.second);
  });
  return pairs;
}
}  // namespace supermap_kernels
