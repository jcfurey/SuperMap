#include "supermap_kernels/tracking.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace supermap_kernels {
namespace {
using Measurement = std::array<double, 4>;
using Covariance = std::array<double, 36>;

Measurement measure(const double* box) {
  return {(box[0]+box[2])*0.5, (box[1]+box[3])*0.5, box[2]-box[0], box[3]-box[1]};
}

// Since H selects the first four coordinates and R is diagonal, conditioning
// one measurement at a time is exactly the joint Kalman update. This also
// avoids losing small R on the diagonal of a nearly rank-deficient HPH'.
struct Step {
  double innovation_variance;
  std::array<double, 6> gain;
};

Step condition(Covariance& p, int k, double variance) {
  Step step{};
  const double s = p[k*6+k] + variance;
  if (!(variance > 0) || !(s > 0) || !std::isfinite(s)) {
    throw std::invalid_argument("invalid track innovation variance");
  }
  step.innovation_variance = s;
  auto& gain = step.gain;
  for (int i=0; i<6; ++i) gain[i] = p[i*6+k] / s;

  // If R is below half the significant bits of Pkk, even a rounded
  // Joseph product can destroy the conditional variance of another,
  // strongly correlated component. Evaluate the equivalent
  // (Pij Pkk - Pik Pkj + Pij R) / (Pkk + R) using a compensated
  // determinant. Scale one factor by a power of two to avoid overflow.
  const bool compensate = p[k*6+k] * std::sqrt(std::numeric_limits<double>::epsilon()) > variance;
  int exponent = 0;
  const double pivot = compensate ? std::frexp(p[k*6+k], &exponent) : 0;
  const double noise = compensate ? std::ldexp(variance, -exponent) : 0;

  // Joseph form A P A' + K R K', A = I - K e_k'. Keep row/column
  // k intact until all products using the prior have been evaluated.
  // The posterior column k is R K, even when K[k] rounds to one.
  for (int i=0; i<6; ++i) {
    if (i == k) continue;
    const double left_ik = p[i*6+k] - gain[i]*p[k*6+k];
    for (int j=i; j<6; ++j) {
      if (j == k) continue;
      if (compensate) {
        const double a = p[i*6+k], b = std::ldexp(p[k*6+j], -exponent);
        const double product = a*b;
        const double det = std::fma(p[i*6+j], pivot, -product) + std::fma(-a, b, product);
        p[i*6+j] = p[j*6+i] = (det + p[i*6+j]*noise) / (pivot+noise);
        continue;
      }
      const double left_ij = p[i*6+j] - gain[i]*p[k*6+j];
      p[i*6+j] = p[j*6+i] = (left_ij - left_ik*gain[j]) + (gain[i]*variance)*gain[j];
    }
  }
  for (int i=0; i<6; ++i) p[i*6+k] = p[k*6+i] = variance * gain[i];
  return step;
}
}  // namespace

Track predict_track(const Track& prior, double dt, double position_noise,
                    double size_noise, double velocity_noise) {
  // F differs from the identity at just (0,4) and (1,5).
  Track out = prior;
  auto& p = out.covariance;
  for (int i=0; i<2; ++i) {
    out.state[i] += dt * out.state[i+4];
    for (int j=0; j<6; ++j) p[i*6+j] += dt * p[(i+4)*6+j];
  }
  for (int j=0; j<2; ++j) {
    for (int i=0; i<6; ++i) p[i*6+j] += dt * p[i*6+j+4];
  }
  const double rates[] = {position_noise, size_noise, velocity_noise};
  for (int i=0; i<6; ++i) {
    p[i*6+i] += std::max(dt, 1.e-3) * rates[i/2];
    for (int j=i+1; j<6; ++j) p[j*6+i] = p[i*6+j];
  }
  return out;
}

Track update_track(const Track& prior, const double* box, double variance) {
  Track out = prior;
  const auto z = measure(box);
  for (int k=0; k<4; ++k) {
    const Step step = condition(out.covariance, k, variance);
    const double residual = z[k] - out.state[k];
    for (int i=0; i<6; ++i) out.state[i] += step.gain[i] * residual;
    if (step.innovation_variance * std::sqrt(std::numeric_limits<double>::epsilon()) > variance) {
      out.state[k] = z[k] - (variance / step.innovation_variance)*residual;
    }
  }
  return out;
}

void track_gates(const Track& prior, const double* boxes, std::size_t count,
                 double variance, double squared_threshold, bool* accepted) {
  auto covariance = prior.covariance;
  Step steps[4];
  for (int k=0; k<4; ++k) steps[k] = condition(covariance, k, variance);
  for (std::size_t n=0; n<count; ++n) {
    auto z = measure(boxes + 4*n);
    for (int i=0; i<4; ++i) z[i] -= prior.state[i];
    double squared = 0;
    for (int k=0; k<4; ++k) {
      squared += z[k] * (z[k] / steps[k].innovation_variance);
      for (int i=k+1; i<4; ++i) z[i] -= steps[k].gain[i] * z[k];
    }
    accepted[n] = squared <= squared_threshold;
  }
}
}  // namespace supermap_kernels
