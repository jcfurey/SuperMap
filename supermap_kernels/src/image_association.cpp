#include "supermap_kernels/image_association.hpp"
#include "supermap_kernels/object_geometry.hpp"
#include "point_math.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>

namespace supermap_kernels {
namespace {

template<DotMode mode>
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
inline void project_one(const double* box, const double* t, const double* k, double* out) {
  for (int corner=0; corner<8; ++corner) {
    // Select endpoints directly. lo + (hi-lo) can lose the high
    // endpoint when the object spans a wide range of coordinates.
    const double x = box[corner&4 ? 3 : 0];
    const double y = box[corner&2 ? 4 : 1];
    const double z = box[corner&1 ? 5 : 2];
    const double a = detail::dot3<mode>(t,x,y,z) + t[3];
    const double b = detail::dot3<mode>(t+4,x,y,z) + t[7];
    const double depth = detail::dot3<mode>(t+8,x,y,z) + t[11];
    const double divisor = depth==0. ? 1.e-9 : depth;
    const double u = detail::dot3<mode>(k,a,b,depth)/divisor;
    const double v = detail::dot3<mode>(k+3,a,b,depth)/divisor;
    if (!corner) {
      out[0] = out[2] = u;
      out[1] = out[3] = v;
      out[4] = out[5] = depth;
    } else {
      out[0] = std::min(out[0],u);
      out[1] = std::min(out[1],v);
      out[2] = std::max(out[2],u);
      out[3] = std::max(out[3],v);
      out[4] = std::min(out[4],depth);
      out[5] = std::max(out[5],depth);
    }
  }
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("fma")))
void project_fma(const double* box, const double* t, const double* k, double* out) {
  project_one<DotMode::Fused>(box,t,k,out);
}
#endif
}  // namespace

void project_box_views(const double* boxes, std::size_t n, const Transform4d& t,
                       const double* k, int width, int height, DotMode mode,
                       double* envelopes, bool* visible) {
  if ((n && (!boxes || !k || !envelopes || !visible)) || n>std::numeric_limits<std::size_t>::max()/6) {
    throw std::invalid_argument("invalid view buffers");
  }
  auto project = mode==DotMode::Fused ? project_one<DotMode::Fused> : project_one<DotMode::Separate>;
#if defined(__x86_64__) && defined(__GNUC__)
  if (mode==DotMode::Fused && __builtin_cpu_supports("fma")) project = project_fma;
#endif
  for (std::size_t i=0; i<n; ++i) {
    auto* out = envelopes+6*i;
    project(boxes+6*i,t.data(),k,out);
    visible[i] = out[5]>0 && (out[4]<=0 || (out[2]+1>0 && out[3]+1>0 &&
                                              out[0]-1<width && out[1]-1<height));
  }
}

std::vector<double> image_association_cost(const double* predicted, std::size_t n,
                                            const double* detections, std::size_t m,
                                            const Track* tracks, const LabelBelief* beliefs,
                                            const std::string* labels, const AssociationOptions& options) {
  if (!n || !m) return {};
  if ((beliefs==nullptr)!=(labels==nullptr) || std::max(n,m)>std::numeric_limits<std::size_t>::max()/4) {
    throw std::invalid_argument("invalid image association inputs");
  }
  auto cost = object_box_iou_matrix(predicted,n,detections,m,2);
  // Only factor a track's innovation covariance if at least one box
  // survived both the IoU and label tests. Reuse storage across rows.
  std::vector<double> boxes;
  std::vector<std::size_t> columns;
  std::unique_ptr<bool[]> accepted;
  if (tracks) {
    boxes.reserve(4*m);
    columns.reserve(m);
    accepted = std::make_unique<bool[]>(m);
  }
  for (std::size_t i=0; i<n; ++i) {
    boxes.clear();
    columns.clear();
    for (std::size_t j=0; j<m; ++j) {
      const auto k = i*m+j;
      const double iou = cost[k];
      cost[k] = options.invalid_cost;
      if (!(iou>=options.iou_threshold)) continue;
      double penalty = 0;
      if (beliefs) {
        const auto& belief = beliefs[i];
        const auto found = std::find_if(belief.begin(),belief.end(),
                                       [&](const auto& row) { return row.first==labels[j]; });
        if (found==belief.end() || !(found->second>=options.min_mass)) continue;
        penalty = options.label_weight*(1.-found->second);
      }
      cost[k] = 1.-iou+penalty;
      if (tracks) {
        boxes.insert(boxes.end(),detections+4*j,detections+4*j+4);
        columns.push_back(k);
      }
    }
    if (columns.empty()) continue;
    track_gates(tracks[i],boxes.data(),columns.size(),options.measurement_variance,
                options.gate_threshold,accepted.get());
    for (std::size_t k=0; k<columns.size(); ++k) {
      if (!accepted[k]) cost[columns[k]] = options.invalid_cost;
    }
  }
  return cost;
}
}  // namespace supermap_kernels
