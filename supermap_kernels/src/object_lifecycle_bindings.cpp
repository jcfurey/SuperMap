#include "supermap_kernels/object_lifecycle.hpp"
#include "binding_arrays.hpp"

#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace sk = supermap_kernels;
using Doubles = sk::bindings::Array<double>;

void bind_object_lifecycle(py::module_& m) {
  m.def("count_evidence", [](const py::list& groups) {
    py::list rows;
    for (auto group : groups) {
      auto states = py::cast<sk::bindings::Array<std::int64_t>>(group);
      if (states.ndim()!=1) throw py::value_error("expected one state per return");
      const auto counts = sk::count_evidence(states.data(), states.size());
      rows.append(py::make_tuple(counts.first,counts.second));
    }
    return rows;
  });
  m.def("assess_body", [](const Doubles& points, const Doubles& odds, const Doubles& membership,
                          std::size_t contradicted, double disappeared, double active,
                          double extent, double span, double prune_odds, double prune_membership,
                          bool seen_through, bool lost_geometry, bool can_occlude, bool stale) {
    if (points.ndim()!=2 || points.shape(1)!=3 || odds.ndim()!=1 || odds.size()!=points.shape(0) ||
        (extent>0 && (membership.ndim()!=1 || membership.size()!=odds.size()))) {
      throw py::value_error("expected aligned points, log odds and compact-body membership");
    }
    auto action = sk::assess_body(points.data(), odds.data(), membership.data(), odds.size(),
                                 {contradicted,disappeared,active,extent,span,prune_odds,prune_membership,
                                  seen_through,lost_geometry,can_occlude,stale});
    switch (action) {
      case sk::BodyAction::Disappear: return "disappeared";
      case sk::BodyAction::Unlocalize: return "unlocalized";
      case sk::BodyAction::Occlude: return "occluded";
      default: return "";
    }
  });
  m.def("observe_label", [](const py::dict& belief, const std::string& label, double score,
                            double p_self, double p_other, double new_mass, double prune) {
    sk::LabelBelief prior;
    prior.reserve(belief.size());
    for (auto row : belief) prior.emplace_back(py::cast<std::string>(row.first),py::cast<double>(row.second));
    py::dict result;
    for (const auto& row : sk::observe_label(prior,label,score,p_self,p_other,new_mass,prune)) {
      result[py::str(row.first)] = row.second;
    }
    return result;
  });
}
