#include "supermap_kernels/scene_graph.hpp"

#include <cmath>

int main() {
  using namespace supermap_kernels;
  const bool supports[] = {false,true};
  SceneLimits limits{0.,0.1,0.05,1.,0.5};
  const double touching[] = {0.,0.,0.,0.1,0.,0., 0.1,0.,0.,0.2,0.,0.};
  auto pairs = scene_relations(touching,supports,2,limits);
  if (pairs.size()!=1 || !pairs[0].beside) return 1;
  const double stacked[] = {3.8,0.,1.,4.2,0.1,1.2, 0.,0.,0.,4.,1.,1.};
  pairs = scene_relations(stacked,supports,2,limits);
  if (pairs.size()!=1 || !pairs[0].on_first || pairs[0].on_second || pairs[0].beside) return 2;
  limits.footprint_fraction = std::nextafter(0.5,1.);
  if (!scene_relations(stacked,supports,2,limits).empty()) return 3;
  return 0;
}
