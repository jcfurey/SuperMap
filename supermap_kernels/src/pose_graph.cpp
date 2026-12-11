#include "supermap_kernels/pose_graph.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace supermap_kernels {

bool is_rigid_transform(const Transform4d& t) {
  for (double v : t) {
    if (!std::isfinite(v)) return false;
  }
  // Match the absolute and relative tolerances of the NumPy reference.
  if (std::abs(t[12]) > 1e-8 || std::abs(t[13]) > 1e-8 ||
      std::abs(t[14]) > 1e-8 || std::abs(t[15] - 1.) > 1e-8 + 1e-5) return false;
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      const double dot = t[i]*t[j] + t[4+i]*t[4+j] + t[8+i]*t[8+j];
      if (!(i == j ? std::abs(dot - 1.) <= 2e-5 : std::abs(dot) <= 1e-5)) return false;
    }
  }
  const double det = t[0]*(t[5]*t[10] - t[6]*t[9]) - t[1]*(t[4]*t[10] - t[6]*t[8])
                   + t[2]*(t[4]*t[9] - t[5]*t[8]);
  return std::abs(det - 1.) <= 2e-5;
}

Transform4d explicit_transform(const PoseSample& pose) {
  const auto& p = pose.translation;
  const auto& q = pose.xyzw;
  const double norm = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
  if (!std::isfinite(norm) || std::abs(norm - 1.) > 1e-3 ||
      !std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
    throw std::invalid_argument("pose graph requires a finite unit quaternion");
  }
  const double x = q[0]/norm, y = q[1]/norm, z = q[2]/norm, w = q[3]/norm;
  // NumPy scalar ** 2 calls libm pow. Prevent strength reduction to x*x,
  // which differs by an ulp for some inputs and changes saved corrections.
  volatile double exponent = 2.;
  const double xx = std::pow(x, exponent), yy = std::pow(y, exponent), zz = std::pow(z, exponent);
  return {1.-2.*(yy+zz), 2.*(x*y-z*w), 2.*(x*z+y*w), p[0],
          2.*(x*y+z*w), 1.-2.*(xx+zz), 2.*(y*z-x*w), p[1],
          2.*(x*z-y*w), 2.*(y*z+x*w), 1.-2.*(xx+yy), p[2],
          0., 0., 0., 1.};
}

std::vector<CorrectionTrack> decode_corrections(
    const std::vector<OdometrySession>& sessions,
    const std::vector<CorrectionKeyframe>& frames) {
  if (frames.size() > max_correction_keyframes) {
    throw std::invalid_argument("pose graph keyframe capacity exceeded");
  }
  std::unordered_set<std::int64_t> known;
  if (sessions.empty()) throw std::invalid_argument("session starts must be strictly increasing");
  std::vector<std::vector<std::size_t>> groups(sessions.size());
  std::vector<std::size_t> populated;
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    if (!std::isfinite(sessions[i].start) || (i && sessions[i-1].start >= sessions[i].start)) {
      throw std::invalid_argument("session starts must be strictly increasing");
    }
    if (!known.insert(sessions[i].id).second) throw std::invalid_argument("invalid session table");
  }
  for (std::size_t i = 0; i < frames.size(); ++i) {
    const auto& f = frames[i];
    const auto next = std::upper_bound(sessions.begin(), sessions.end(), f.stamp,
        [](double stamp, const OdometrySession& s) { return stamp < s.start; });
    if (!std::isfinite(f.stamp) || next == sessions.begin() || (next-1)->id != f.session) {
      throw std::invalid_argument("keyframe outside its odometry session");
    }
    const auto index = static_cast<std::size_t>(next - sessions.begin() - 1);
    if (groups[index].empty()) populated.push_back(index);
    groups[index].push_back(i);
  }
  std::vector<CorrectionTrack> result;
  result.reserve(populated.size());
  for (auto index : populated) {
    auto& group = groups[index];
    auto earlier = [&](std::size_t i, std::size_t j) { return frames[i].stamp < frames[j].stamp; };
    if (!std::is_sorted(group.begin(), group.end(), earlier)) {
      std::sort(group.begin(), group.end(), earlier);
    }
    CorrectionTrack track{sessions[index].id, {}, {}};
    track.times.reserve(group.size());
    track.poses.reserve(group.size());
    for (auto i : group) {
      if (!track.times.empty() && frames[i].stamp <= track.times.back()) {
        throw std::invalid_argument("keyframe times must be strictly increasing per session");
      }
      track.times.push_back(frames[i].stamp);
      track.poses.push_back(explicit_transform(frames[i].map_from_odometry));
    }
    result.push_back(std::move(track));
  }
  return result;
}

}  // namespace supermap_kernels
