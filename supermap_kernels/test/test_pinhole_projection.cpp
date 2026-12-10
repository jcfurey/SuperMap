#include "supermap_kernels/pinhole_projection.hpp"

#include <array>
#include <limits>
#include <stdexcept>

int main() {
  using namespace supermap_kernels;
  PinholeCamera camera{{1,0,0,0,1,0,0,0,1}, {0,0,0}, 1,1,2,2,5,5};
  const double points[] = {0,0,1, .5,1.5,1, 0,0,-1, 5,0,1,
                           std::numeric_limits<double>::quiet_NaN(),0,1};
  std::array<std::int32_t,5> u{},v{};
  std::array<double,5> z{};
  project_pinhole_cpu(points,5,&camera,1,u.data(),v.data(),z.data());
  if (u != std::array<std::int32_t,5>{2,2,-1,-1,-1} ||
      v != std::array<std::int32_t,5>{2,4,-1,-1,-1} ||
      z != std::array<double,5>{1,1,0,0,0}) return 1;
  // Validation happens before writes.
  camera.fx = 0;
  auto before = u;
  try { project_pinhole_cpu(points,5,&camera,1,u.data(),v.data(),z.data()); return 2; }
  catch (const std::invalid_argument&) {}
  if (u != before) return 3;
  return 0;
}
