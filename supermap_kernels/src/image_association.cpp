#include "supermap_kernels/image_association.hpp"
#include "supermap_kernels/object_geometry.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>

namespace supermap_kernels {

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
