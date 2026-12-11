#pragma once

#include "supermap_kernels/object_lifecycle.hpp"
#include "supermap_kernels/tracking.hpp"

namespace supermap_kernels {

struct AssociationOptions {
  double iou_threshold, min_mass, label_weight;
  double measurement_variance, gate_threshold, invalid_cost;
};

// Costs for a rectangular assignment solver, in caller order. A null
// tracks array disables motion gating. Beliefs and labels are optional
// together. A missing label is incompatible even if min_mass is zero.
std::vector<double> image_association_cost(const double* predicted, std::size_t n,
                                            const double* detections, std::size_t m,
                                            const Track* tracks, const LabelBelief* beliefs,
                                            const std::string* labels, const AssociationOptions& options);

}  // namespace supermap_kernels
