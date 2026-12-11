#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace supermap_kernels {

// Counts of observable and contradicted returns. Occluded and unread
// rays are excluded from the denominator of the scene agreement test.
std::pair<std::size_t,std::size_t> count_evidence(const std::int64_t* states, std::size_t n);

struct BodyEvidence {
  std::size_t contradicted;
  double disappeared_fraction, active_fraction;
  double min_extent_fraction;  // zero disables compact-body checks
  double min_span, prune_odds, prune_membership;
  bool seen_through, lost_geometry, can_occlude, stale;
};

enum class BodyAction { Keep, Disappear, Unlocalize, Occlude };

// Called only after the camera has measured at least one point. The caller
// handles unknown/no-depth views and retains the historical box on geometry loss.
BodyAction assess_body(const double* xyz, const double* odds, const double* membership,
                       std::size_t n, const BodyEvidence& evidence);

// Order is significant for equal posteriors and for persisted instance state.
using LabelBelief = std::vector<std::pair<std::string,double>>;
LabelBelief observe_label(const LabelBelief& prior, const std::string& observed, double score,
                          double p_self, double p_other, double new_mass, double prune_threshold);

}  // namespace supermap_kernels
