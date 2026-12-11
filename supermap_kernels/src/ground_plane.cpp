#include "supermap_kernels/ground_plane.hpp"
#include "spatial_grid.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace supermap_kernels {
namespace {
using Point = std::array<double, 3>;
using detail::Cell;

// Lowest return, first input on ties. Order the winners by their actual
// XY cell coordinates even when the bounding grid exceeds int64 range.
std::vector<Point> lowest_returns(const double* xyz, const std::vector<Cell>& cells,
                                  const std::vector<std::size_t>& rows,
                                  const Cell& lo, const Cell& hi) {
  std::vector<Point> seeds;
  auto append = [&](std::size_t i) {
    const auto* p = xyz + 3*rows[i];
    seeds.push_back({p[0], p[1], p[2]});
  };
  const auto nx = hi.x - lo.x + 1, ny = hi.y - lo.y + 1;
  const auto n = cells.size();
  if (static_cast<double>(nx)*ny <= std::max(4.*n, 4096.)) {
    std::vector<std::size_t> best(static_cast<std::size_t>(nx*ny), n);
    for (std::size_t i = 0; i < n; ++i) {
      auto& index = best[(cells[i].x-lo.x)*ny + (cells[i].y-lo.y)];
      if (index == n || xyz[3*rows[i]+2] < xyz[3*rows[index]+2]) index = i;
    }
    for (auto index : best) if (index != n) append(index);
  } else {
    std::unordered_map<Cell, std::size_t, detail::CellHash> best;
    for (std::size_t i = 0; i < n; ++i) {
      auto& index = best.emplace(cells[i], i).first->second;
      if (xyz[3*rows[i]+2] < xyz[3*rows[index]+2]) index = i;
    }
    std::vector<std::size_t> indices;
    indices.reserve(best.size());
    for (const auto& kv : best) indices.push_back(kv.second);
    std::sort(indices.begin(), indices.end(), [&](auto i, auto j) { return cells[i] < cells[j]; });
    for (auto index : indices) append(index);
  }
  return seeds;
}

// Work in a local frame, with the larger XY column first. Remove its
// component from the second column before solving for the second slope.
// This preserves the width of long narrow patches, which can disappear
// when subtracting the two terms of a determinant or trace formula.
bool solve_plane(const std::vector<Point>& points, const std::vector<char>& inliers,
                 const Point& origin, double min_spread, Point& mean, Point& slope) {
  std::size_t n = 0;
  mean = {};
  for (std::size_t i = 0; i < points.size(); ++i) {
    if (!inliers[i]) continue;
    ++n;
    for (int d = 0; d < 3; ++d) mean[d] += points[i][d] - origin[d];
  }
  if (n < 3) return false;
  for (auto& m : mean) m /= n;
  auto centered = [&](std::size_t i, int d) { return (points[i][d] - origin[d]) - mean[d]; };
  double xx = 0., xy = 0., yy = 0., xz = 0., yz = 0.;
  for (std::size_t i = 0; i < points.size(); ++i) {
    if (!inliers[i]) continue;
    const double x = centered(i, 0), y = centered(i, 1), z = centered(i, 2);
    xx += x*x; xy += x*y; yy += y*y; xz += x*z; yz += y*z;
  }
  const int u = yy > xx ? 1 : 0, v = 1-u;
  const double uu = std::max(xx, yy);
  if (!(uu > 0. && std::isfinite(uu))) return false;
  const double alpha = xy/uu, beta = (u ? yz : xz)/uu;
  double vv = 0., vz = 0.;
  for (std::size_t i = 0; i < points.size(); ++i) {
    if (!inliers[i]) continue;
    const double a = centered(i, u), b = centered(i, v) - alpha*a;
    vv += b*b;
    vz += b*(centered(i, 2) - beta*a);
  }
  // Product of the eigenvalues of the scatter matrix = uu * vv.
  // Compare the smaller eigenvalue of the *sample* covariance (n-1).
  const double largest = .5*xx + .5*yy + std::hypot(.5*(xx-yy), xy);
  if (!(vv > 0. && (uu/largest)*vv/(n-1) >= min_spread)) return false;
  slope[v] = vz/vv;
  slope[u] = beta - alpha*slope[v];
  slope[2] = (origin[2] + mean[2]) - slope[0]*(origin[0]+mean[0]) - slope[1]*(origin[1]+mean[1]);
  return std::isfinite(slope[2]);
}
}  // namespace

GroundFit fit_ground_plane(const double* xyz, std::size_t n, double tolerance_m,
                           double max_slope, double cell_m, int iterations) {
  if ((n && !xyz) || n > std::numeric_limits<std::size_t>::max()/3 ||
      !std::isfinite(tolerance_m) || tolerance_m < 0. || !std::isfinite(max_slope) ||
      max_slope < 0. || !std::isfinite(cell_m) || cell_m <= 0. || iterations < 0) {
    throw std::invalid_argument("invalid ground plane inputs");
  }
  std::vector<Cell> cells;
  std::vector<std::size_t> rows;
  cells.reserve(n);
  rows.reserve(n);
  Cell lo{}, hi{};
  for (std::size_t i = 0; i < n; ++i) {
    const auto* p = xyz+3*i;
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) continue;
    const double x = std::floor(p[0]/cell_m), y = std::floor(p[1]/cell_m);
    if (!(std::abs(x) < 1e18 && std::abs(y) < 1e18)) return {GroundStatus::OutOfRange, {}};
    const Cell c{static_cast<std::int64_t>(x), static_cast<std::int64_t>(y), 0};
    if (cells.empty()) lo = hi = c;
    lo.x = std::min(lo.x, c.x); lo.y = std::min(lo.y, c.y);
    hi.x = std::max(hi.x, c.x); hi.y = std::max(hi.y, c.y);
    cells.push_back(c);
    rows.push_back(i);
  }
  if (cells.empty()) return {GroundStatus::Empty, {}};
  const auto seeds = lowest_returns(xyz, cells, rows, lo, hi);
  const auto s = seeds.size();
  std::vector<std::size_t> order(s);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return seeds[a][2] < seeds[b][2]; });
  const Point& anchor = seeds[order[(s-1)/10]];
  const GroundFit level{GroundStatus::Level, {0., 0., anchor[2]}};
  if (!iterations) return level;
  std::vector<char> inliers(s);
  for (std::size_t i = 0; i < s; ++i) {
    const double reach = tolerance_m + max_slope*std::hypot(seeds[i][0]-anchor[0], seeds[i][1]-anchor[1]);
    inliers[i] = std::abs(seeds[i][2]-anchor[2]) <= reach;
  }
  Point plane{}, mean{};
  for (int iteration = 0; iteration < iterations; ++iteration) {
    if (!solve_plane(seeds, inliers, anchor, (cell_m/2.)*(cell_m/2.), mean, plane) ||
        !(std::hypot(plane[0], plane[1]) <= max_slope)) return level;
    for (std::size_t i = 0; i < s; ++i) {
      const double dx = (seeds[i][0]-anchor[0])-mean[0], dy = (seeds[i][1]-anchor[1])-mean[1];
      const double dz = (seeds[i][2]-anchor[2])-mean[2];
      inliers[i] = std::abs(dz - (plane[0]*dx + plane[1]*dy)) <= tolerance_m;
    }
  }
  return {GroundStatus::Fitted, plane};
}
}  // namespace supermap_kernels
