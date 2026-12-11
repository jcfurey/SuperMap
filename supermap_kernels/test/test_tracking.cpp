#include "supermap_kernels/tracking.hpp"

#include <cmath>

int main() {
  using namespace supermap_kernels;
  Track prior{};
  prior.state = {1, 1, 2, 2, 6, 4};
  for (int i=0; i<6; ++i) prior.covariance[7*i] = 100;
  const auto predicted = predict_track(prior, 0.5, 640, 250, 200);
  if (predicted.state[0]!=4 || predicted.state[1]!=3 || predicted.covariance[0]!=445 ||
      predicted.covariance[4]!=50 || predicted.covariance[24]!=50) return 1;
  const double boxes[] = {0,0,2,2, 25,0,27,2};
  bool accepted[2];
  track_gates(prior, boxes, 2, 25, 5, accepted);
  if (!accepted[0] || !accepted[1]) return 2;
  track_gates(prior, boxes, 2, 25, std::nextafter(5.,0.), accepted);
  if (!accepted[0] || accepted[1]) return 3;
  // One shared unknown measured four times. The joint innovation matrix
  // would be singular in double precision if we added 25 to 1e18 first.
  prior.covariance.fill(1.e18);
  auto result = update_track(prior, boxes, 25);
  for (double p : result.covariance) if (!(std::abs(p - 6.25)<1.e-12)) return 4;
  track_gates(prior, boxes, 2, 25, 9.4877, accepted);
  if (!accepted[0] || accepted[1]) return 5;
  return 0;
}
