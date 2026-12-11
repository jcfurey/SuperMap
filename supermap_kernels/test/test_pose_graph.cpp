#include "supermap_kernels/pose_graph.hpp"
#include "supermap_kernels/point_transform.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace supermap_kernels;

int main() {
  const double s = std::sqrt(.5);
  const PoseSample quarter_turn{{1., -2., 3.}, {0., 0., s, s}};
  const auto t = explicit_transform(quarter_turn);
  const Transform4d expected{0., -1., 0., 1., 1., 0., 0., -2., 0., 0., 1., 3., 0., 0., 0., 1.};
  for (std::size_t i = 0; i < t.size(); ++i) {
    if (std::abs(t[i] - expected[i]) > 1e-15) return 1;
  }
  if (!is_rigid_transform(t)) return 2;
  auto invalid = t;
  invalid[10] = -1.;
  if (is_rigid_transform(invalid)) return 3;  // reflection
  invalid = t;
  invalid[3] = std::numeric_limits<double>::infinity();
  if (is_rigid_transform(invalid)) return 4;
  const std::vector<OdometrySession> sessions{{1., 42}, {5., 3}};
  std::vector<CorrectionKeyframe> frames{
      {3, 5., quarter_turn}, {42, 3., quarter_turn}, {42, 1., quarter_turn}};
  const auto tracks = decode_corrections(sessions, frames);
  if (tracks.size() != 2 || tracks[0].session != 3 || tracks[1].session != 42 ||
      tracks[1].times != std::vector<double>{1., 3.} || tracks[1].poses[1] != t) return 5;
  const auto rejects = [&](CorrectionKeyframe extra) {
    auto changed = frames;
    changed.push_back(extra);
    try {
      decode_corrections(sessions, changed);
      return false;
    } catch (const std::invalid_argument&) {
      return true;
    }
  };
  if (!rejects(frames[0]) || !rejects({42, 5., quarter_turn}) ||
      !rejects({3, 4., quarter_turn}) || !rejects({42, .9, quarter_turn}) ||
      !rejects({3, 8., {{}, {0., 0., 0., 0.}}})) return 6;
  const double input[]{3., 2., 4., 8., std::numeric_limits<double>::quiet_NaN(), 5.};
  for (auto mode : {DotMode::Fused, DotMode::Separate}) {
    double output[6]{};
    if (transform_xyz(input, 2, expected, mode, true, output) != 1 ||
        output[0] != -1. || output[1] != 1. || output[2] != 7. ||
        output[3] != 8. || !std::isnan(output[4]) || output[5] != 5.) return 7;
  }
  return 0;
}
