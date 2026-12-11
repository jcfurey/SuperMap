#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace supermap_kernels {

using Transform4d = std::array<double, 16>;  // row-major, translation in the last column

struct PoseSample {
  std::array<double, 3> translation;
  std::array<double, 4> xyzw;
};

struct OdometrySession {
  double start;
  std::int64_t id;
};

struct CorrectionKeyframe {
  std::int64_t session;
  double stamp;
  PoseSample map_from_odometry;
};

struct CorrectionTrack {
  std::int64_t session;
  std::vector<double> times;
  std::vector<Transform4d> poses;
};

constexpr std::size_t max_correction_keyframes = 100000;

bool is_rigid_transform(const Transform4d& transform);
Transform4d explicit_transform(const PoseSample& pose);

// Sessions are in strictly increasing start time order. A keyframe at a
// restart belongs to the new epoch. Return only populated tracks, in order
// of first appearance. No part of a malformed revision is published.
std::vector<CorrectionTrack> decode_corrections(
    const std::vector<OdometrySession>& sessions,
    const std::vector<CorrectionKeyframe>& frames);

}  // namespace supermap_kernels
