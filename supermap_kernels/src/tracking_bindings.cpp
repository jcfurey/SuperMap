#include "supermap_kernels/tracking.hpp"
#include "supermap_kernels/scene_graph.hpp"
#include "supermap_kernels/image_association.hpp"
#include "binding_arrays.hpp"

#include <pybind11/pybind11.h>
#include <cmath>
#include <cstring>

namespace py = pybind11;
namespace sk = supermap_kernels;
namespace {
using Doubles = sk::bindings::Array<double>;

sk::Track read_track(const Doubles& x, const Doubles& p) {
  if (x.ndim()!=1 || x.size()!=6 || p.ndim()!=2 || p.shape(0)!=6 || p.shape(1)!=6) {
    throw py::value_error("expected state (6,) and covariance (6,6)");
  }
  sk::Track track;
  std::memcpy(track.state.data(), x.data(), 6*sizeof(double));
  std::memcpy(track.covariance.data(), p.data(), 36*sizeof(double));
  return track;
}

py::tuple write_track(const sk::Track& track) {
  return py::make_tuple(Doubles(6, track.state.data()), Doubles({6,6}, track.covariance.data()));
}

// Retain the scalar Python semantics for float32 boxes, NaNs and custom
// box representations. The common path copies four doubles per box.
bool read_boxes(const py::list& input, std::vector<double>& output) {
  output.resize(4*input.size());
  auto* out = output.data();
  for (auto obj : input) {
    if (!Doubles::check_(obj)) return false;
    const auto box = py::reinterpret_borrow<Doubles>(obj);
    if (box.ndim()!=1 || box.size()!=4) return false;
    std::memcpy(out,box.data(),4*sizeof(double));
    for (int j=0; j<4; ++j) if (!std::isfinite(out[j])) return false;
    out += 4;
  }
  return true;
}

py::object image_cost(const py::list& predicted, const py::list& detections,
                      const py::object& filters, const py::object& priors, const py::object& names,
                      double iou, double min_mass, double weight, double variance, double gate, double invalid) {
  const auto n = predicted.size(), m = detections.size();
  if ((!filters.is_none() && py::len(filters)!=n) || (priors.is_none()!=names.is_none()) ||
      (!priors.is_none() && (py::len(priors)!=n || py::len(names)!=m))) {
    throw py::value_error("inconsistent track, detection and label counts");
  }
  std::vector<double> a,b;
  if (!read_boxes(predicted,a) || !read_boxes(detections,b)) return py::none();
  std::vector<sk::Track> tracks;
  std::vector<sk::LabelBelief> beliefs;
  std::vector<std::string> labels;
  if (!filters.is_none()) {
    tracks.reserve(n);
    for (auto obj : filters) {
      tracks.push_back(read_track(py::cast<Doubles>(obj.attr("state")),
                                  py::cast<Doubles>(obj.attr("covariance"))));
    }
    if (tracks.size()!=n) throw py::value_error("missing track data");
  }
  if (!priors.is_none()) {
    beliefs.reserve(n);
    for (auto obj : priors) {
      auto prior = py::cast<py::dict>(obj);
      auto& row = beliefs.emplace_back();
      row.reserve(prior.size());
      for (auto item : prior) row.emplace_back(py::cast<std::string>(item.first),py::cast<double>(item.second));
    }
    labels.reserve(m);
    for (auto obj : names) labels.push_back(py::cast<std::string>(obj));
    if (beliefs.size()!=n || labels.size()!=m) throw py::value_error("missing labels");
  }
  std::vector<double> cost;
  {
    py::gil_scoped_release release;
    cost = sk::image_association_cost(a.data(),n,b.data(),m,tracks.empty() ? nullptr : tracks.data(),
                                      beliefs.empty() ? nullptr : beliefs.data(),
                                      labels.empty() ? nullptr : labels.data(),
                                      {iou,min_mass,weight,variance,gate,invalid});
  }
  return sk::bindings::vector_array(std::move(cost)).reshape({n,m});
}
}  // namespace

void bind_tracking(py::module_& m) {
  m.def("project_box_views", [](const Doubles& boxes, const Doubles& k, const Doubles& transform,
                                int width, int height, bool fused) {
    if (boxes.ndim()!=2 || boxes.shape(1)!=6 || k.ndim()!=2 || k.shape(0)!=3 || k.shape(1)!=3 ||
        transform.ndim()!=2 || transform.shape(0)!=4 || transform.shape(1)!=4) {
      throw py::value_error("expected boxes (n,6), intrinsics (3,3) and camera transform (4,4)");
    }
    sk::Transform4d t;
    std::memcpy(t.data(),transform.data(),16*sizeof(double));
    Doubles envelopes({boxes.shape(0),boxes.shape(1)});
    py::array_t<bool> visible(boxes.shape(0));
    sk::project_box_views(boxes.data(),boxes.shape(0),t,k.data(),width,height,
                          fused ? sk::DotMode::Fused : sk::DotMode::Separate,
                          envelopes.mutable_data(),visible.mutable_data());
    return py::make_tuple(visible,envelopes);
  });
  m.def("image_association_cost", &image_cost);
  m.def("scene_relations", [](const Doubles& boxes, const sk::bindings::Array<bool>& supports,
                             double radius, double z, double iou, double distance, double fraction) {
    if (boxes.ndim()!=2 || boxes.shape(1)!=6 || supports.ndim()!=1 || supports.size()!=boxes.shape(0)) {
      throw py::value_error("expected boxes (n,6) and support flags (n,)");
    }
    std::vector<sk::ScenePair> results;
    {
      py::gil_scoped_release unlock;
      results = sk::scene_relations(boxes.data(), supports.data(), supports.size(),
                                    {radius, z, iou, distance, fraction});
    }
    py::list rows;
    for (const auto& pair : results) {
      rows.append(py::make_tuple(pair.first, pair.second, pair.on_first, pair.on_second,
                                 pair.beside, pair.distance_boundary));
    }
    return rows;
  });
  m.def("predict_track", [](const Doubles& state, const Doubles& p, double dt, double position,
                             double size, double velocity) {
    return write_track(sk::predict_track(read_track(state,p), dt, position, size, velocity));
  });
  m.def("update_track", [](const Doubles& state, const Doubles& p, const Doubles& box, double variance) {
    if (box.ndim()!=1 || box.size()!=4) throw py::value_error("expected one box (4,)");
    return write_track(sk::update_track(read_track(state,p), box.data(), variance));
  });
  m.def("track_gates", [](const Doubles& state, const Doubles& p, const Doubles& boxes,
                          double variance, double threshold) {
    if (boxes.ndim()!=2 || boxes.shape(1)!=4) throw py::value_error("expected boxes (n,4)");
    py::array_t<bool> accepted(boxes.shape(0));
    sk::track_gates(read_track(state,p), boxes.data(), boxes.shape(0), variance, threshold,
                    accepted.mutable_data());
    return accepted;
  });
}
