#include "supermap_kernels/ground_plane.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace supermap_kernels;

int main() {
  const auto check = [](double length, double width, double cell, double offset) {
    std::vector<double> p;
    for (double x : {0., length}) {
      for (double y : {0., width}) {
        for (double h : {3., 0.}) {
          p.insert(p.end(), {offset+x, offset+y, .0625*x+.125*y+1.+h});
        }
      }
    }
    const auto result = fit_ground_plane(p.data(), p.size()/3, .1, .25, cell, 3);
    return result.status == GroundStatus::Fitted && std::abs(result.plane[0]-.0625) < 1e-12 &&
           std::abs(result.plane[1]-.125) < 1e-12 &&
           std::abs(result.plane[2]-(1.-.1875*offset)) < 1e-8;
  };
  if (!check(8., 4., .5, 1e8)) return 1;
  if (!check(0x1p32, 0x1p32-1., 1., 0.)) return 2;
  if (!check(0x1p20, 0x1p-8, 0x1p-10, 0.)) return 3;
  const double line[]{0., 0., 1., 1., 1., 1.1, 2., 2., 1.2, 3., 3., 1.3};
  const auto fallback = fit_ground_plane(line, 4, .15, .25, .5, 3);
  if (fallback.status != GroundStatus::Level || fallback.plane[2] != 1.) return 4;
  if (fit_ground_plane(nullptr, 0, .1, .25, .5, 3).status != GroundStatus::Empty) return 5;
  try {
    fit_ground_plane(line, 4, .1, .25, std::numeric_limits<double>::quiet_NaN(), 3);
    return 6;
  } catch (const std::invalid_argument&) {}
  return 0;
}
