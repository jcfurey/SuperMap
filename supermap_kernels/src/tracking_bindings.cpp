#include "supermap_kernels/tracking.hpp"
#include "supermap_kernels/scene_graph.hpp"
#include "binding_arrays.hpp"

#include <pybind11/pybind11.h>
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
}  // namespace

void bind_tracking(py::module_& m) {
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
