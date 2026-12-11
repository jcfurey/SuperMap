#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define SM_SURFACE_HD __host__ __device__
#else
#define SM_SURFACE_HD
#endif

namespace supermap_kernels::detail {

SM_SURFACE_HD inline double squared_distance(const double* a, const double* b) {
  const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return dx * dx + dy * dy + dz * dz;
}


SM_SURFACE_HD inline void symmetric_eigen3(const double m[3][3], double w[3], double v[3][3]) {
  double a[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      a[i][j] = m[i][j];
      v[i][j] = i == j ? 1.0 : 0.0;
    }
  const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
  const double scale = fabs(a[0][0]) + fabs(a[1][1]) + fabs(a[2][2]) + fabs(a[0][1]) +
                       fabs(a[0][2]) + fabs(a[1][2]);
  for (int sweep = 0; sweep < 64; ++sweep) {
    // Rotations shrink the off-diagonal quadratically; stop at rounding level.
    const double off = fabs(a[0][1]) + fabs(a[0][2]) + fabs(a[1][2]);
    if (off <= 1e-15 * scale) break;
    for (const auto& pq : pairs) {
      const int p = pq[0], q = pq[1];
      const double apq = a[p][q];
      if (apq == 0.0) continue;
      const double diff = a[q][q] - a[p][p];
      if (sweep > 3 && fabs(apq) * 1e18 <= fabs(a[p][p]) && fabs(apq) * 1e18 <= fabs(a[q][q])) {
        a[p][q] = a[q][p] = 0.0;  // negligible next to both diagonal entries
        continue;
      }
      double t;
      if (fabs(apq) * 1e18 <= fabs(diff)) {
        t = apq / diff;
      } else {
        const double theta = 0.5 * diff / apq;
        t = 1.0 / (fabs(theta) + sqrt(theta * theta + 1.0));
        if (theta < 0.0) t = -t;
      }
      const double c = 1.0 / sqrt(t * t + 1.0), s = t * c, tau = s / (1.0 + c);
      a[p][p] -= t * apq;
      a[q][q] += t * apq;
      a[p][q] = a[q][p] = 0.0;
      const int r = 3 - p - q;
      const double arp = a[r][p], arq = a[r][q];
      a[r][p] = a[p][r] = arp - s * (arq + tau * arp);
      a[r][q] = a[q][r] = arq + s * (arp - tau * arq);
      for (int i = 0; i < 3; ++i) {
        const double vip = v[i][p], viq = v[i][q];
        v[i][p] = vip - s * (viq + tau * vip);
        v[i][q] = viq + s * (vip - tau * viq);
      }
    }
  }
  int order[3] = {0, 1, 2};
  for (int i=1;i<3;++i) {
    const int value=order[i];int j=i;
    while (j>0 && a[value][value]<a[order[j-1]][order[j-1]]) {order[j]=order[j-1];--j;}
    order[j]=value;
  }
  double vs[3][3];
  for (int c = 0; c < 3; ++c) {
    w[c] = a[order[c]][order[c]];
    for (int i = 0; i < 3; ++i) vs[i][c] = v[i][order[c]];
  }
  for (int i = 0; i < 3; ++i)
    for (int c = 0; c < 3; ++c) v[i][c] = vs[i][c];
}

// --------------------------------------------------------------------- kernels

// PCA normal and planarity flag of one point from its neighbours (point
// indices, nearest first; neighbour(j) gives the j-th), exactly as
// semantic_mapping.dense_cloud._surface_normals computes them.
template <class Neighbour>
SM_SURFACE_HD inline void normal_from(const double* p, std::size_t count, Neighbour neighbour, double* normal, bool* reliable,
                                        double* eigenvalues=nullptr) {
  const double denominator = static_cast<double>((count>1?count:1));
  // Form the covariance in local coordinates. Summing world coordinates
  // rounds away the sub-voxel mean when the map origin is far away.
  const double* origin = count ? p + 3 * neighbour(0) : nullptr;
  double mean[3] = {0.0, 0.0, 0.0};
  for (std::size_t j = 0; j < count; ++j)
    for (int d = 0; d < 3; ++d) mean[d] += p[3 * neighbour(j) + d] - origin[d];
  for (int d = 0; d < 3; ++d) mean[d] /= denominator;
  double cov[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  for (std::size_t j = 0; j < count; ++j) {
    double c[3];
    for (int d = 0; d < 3; ++d) c[d] = (p[3 * neighbour(j) + d] - origin[d]) - mean[d];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) cov[a][b] += c[a] * c[b];
  }
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) cov[a][b] /= denominator;
  double w[3], v[3][3];
  symmetric_eigen3(cov, w, v);
  for (int d = 0; d < 3; ++d) {
    normal[d] = v[d][0];
    if(eigenvalues)eigenvalues[d]=w[d];
  }
  *reliable = count >= 3 && w[1] > 1e-10 && w[0] <= 0.1 * ((w[0] + w[1] + w[2])<1e-12 ? 1e-12 : (w[0] + w[1] + w[2]));
}

// Whether the graph keeps edge a-b (semantic_mapping.dense_cloud._surface_edges):
// always unless both ends are planar, then only between aligned, coplanar normals.
SM_SURFACE_HD inline bool keep_edge(const double* p, const double* nv, const bool* rel, std::int64_t a, std::int64_t b, double cos_angle,
                      double plane_tolerance) {
  if (!(rel[a] && rel[b])) return true;
  const double* na = nv + 3 * a;
  const double* nb = nv + 3 * b;
  const double delta[3] = {p[3 * b] - p[3 * a], p[3 * b + 1] - p[3 * a + 1], p[3 * b + 2] - p[3 * a + 2]};
  const bool aligned = fabs(na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2]) >= cos_angle;
  const bool flat_a = fabs(na[0] * delta[0] + na[1] * delta[1] + na[2] * delta[2]) <= plane_tolerance;
  const bool flat_b = fabs(nb[0] * delta[0] + nb[1] * delta[1] + nb[2] * delta[2]) <= plane_tolerance;
  return aligned && flat_a && flat_b;
}

}  // namespace supermap_kernels::detail
#undef SM_SURFACE_HD
