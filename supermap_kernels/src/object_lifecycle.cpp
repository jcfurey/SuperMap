#include "supermap_kernels/object_lifecycle.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace supermap_kernels {
namespace {

struct Bounds {
  double lo[3]{}, hi[3]{};
  bool empty = true;

  void add(const double* point) {
    for (int k=0; k<3; ++k) {
      lo[k] = empty ? point[k] : std::min(lo[k], point[k]);
      hi[k] = empty ? point[k] : std::max(hi[k], point[k]);
    }
    empty = false;
  }
};

// Compensated summation preserves small competing hypotheses.
double total_mass(const LabelBelief& belief) {
  double sum = 0, error = 0;
  for (const auto& row : belief) {
    const double x = row.second;
    if (!(x>=0) || !std::isfinite(x)) throw std::invalid_argument("invalid label mass");
    const double next = sum+x;
    error += sum>=x ? (sum-next)+x : (x-next)+sum;
    sum = next;
  }
  return sum + error;
}

void normalize(LabelBelief& belief, double total) {
  if (!(total>0) || !std::isfinite(total)) throw std::invalid_argument("invalid total label mass");
  for (auto& row : belief) row.second /= total;
}

}  // namespace

std::pair<std::size_t,std::size_t> count_evidence(const std::int64_t* states, std::size_t n) {
  std::size_t confirmed = 0, contradicted = 0;
  for (std::size_t i=0; i<n; ++i) {
    confirmed += states[i]==0;
    contradicted += states[i]==2;
  }
  return {confirmed,contradicted};
}

BodyAction assess_body(const double* xyz, const double* odds, const double* membership,
                       std::size_t n, const BodyEvidence& e) {
  if (!n || e.seen_through) return BodyAction::Disappear;
  const bool compact = e.min_extent_fraction>0;
  if (!compact && e.contradicted > std::numeric_limits<std::size_t>::max()-n) {
    throw std::overflow_error("point evidence count overflow");
  }
  if (!odds || (compact && (!xyz || !membership))) throw std::invalid_argument("missing body evidence");
  std::size_t occupied = 0;
  Bounds full, supported;
  if (compact) {
    for (std::size_t i=0; i<n; ++i) {
      occupied += odds[i]>=0;
      full.add(xyz + 3*i);
      if (odds[i]>=e.prune_odds && membership[i]>=e.prune_membership) supported.add(xyz + 3*i);
    }
    if (supported.empty) return BodyAction::Disappear;
    for (int k=0; k<3; ++k) {
      const double span = full.hi[k] - full.lo[k];
      if (span>=e.min_span && supported.hi[k]-supported.lo[k] < span*e.min_extent_fraction) {
        return BodyAction::Disappear;
      }
    }
  } else {
    for (std::size_t i=0; i<n; ++i) occupied += odds[i]>=0;
  }
  const double fraction = static_cast<double>(occupied) / (compact ? n : n+e.contradicted);
  if (fraction<=e.disappeared_fraction) return BodyAction::Disappear;
  if (e.lost_geometry) return BodyAction::Unlocalize;
  if (e.can_occlude && (e.stale || fraction<e.active_fraction)) return BodyAction::Occlude;
  return BodyAction::Keep;
}

LabelBelief observe_label(const LabelBelief& prior, const std::string& observed, double score,
                          double p_self, double p_other, double new_mass, double prune_threshold) {
  if (prior.empty()) return {{observed,1.}};
  const double match = p_other + score*(p_self-p_other);
  if (!(match>=0) || !(p_other>=0) || !std::isfinite(match) || !std::isfinite(p_other)) {
    throw std::invalid_argument("invalid label likelihood");
  }
  LabelBelief result;
  result.reserve(prior.size()+1);
  bool found = false;
  for (const auto& row : prior) {
    const bool same = row.first==observed;
    found |= same;
    result.emplace_back(row.first,row.second*(same ? match : p_other));
  }
  if (!found) result.emplace_back(observed,new_mass*match);
  double total = total_mass(result);
  if (total==0) {
    // An impossible observation carries no information. In particular,
    // do not add the proposed label's mass to a normalized prior.
    result = prior;
    total = total_mass(result);
  }
  normalize(result,total);
  if (prune_threshold>0 && std::any_of(result.begin(),result.end(),[&](const auto& row) {
        return row.second>=prune_threshold;
      })) {
    result.erase(std::remove_if(result.begin(),result.end(),[&](const auto& row) {
      return row.second<prune_threshold;
    }),result.end());
    normalize(result,total_mass(result));
  }
  return result;
}
}  // namespace supermap_kernels
