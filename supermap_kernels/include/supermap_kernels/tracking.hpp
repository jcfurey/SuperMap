#pragma once

#include <array>
#include <cstddef>

namespace supermap_kernels {

// [cx, cy, width, height, vx, vy] in pixels and pixels/s. Matrices are
// symmetric, row major, and owned by the caller. The camera prior is applied
// separately, after prediction, so that it can account for image clipping.
struct Track {
  std::array<double, 6> state;
  std::array<double, 36> covariance;
};

Track predict_track(const Track& prior, double dt, double position_noise,
                    double size_noise, double velocity_noise);

// Measurement coordinates are [x1, y1, x2, y2]. Independent noise with
// variance R in each of the four measured components of the state.
Track update_track(const Track& prior, const double* box, double variance);

// Factor the innovation covariance once per track for all candidate boxes.
void track_gates(const Track& prior, const double* boxes, std::size_t count,
                 double variance, double squared_threshold, bool* accepted);

}  // namespace supermap_kernels
