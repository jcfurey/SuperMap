#include "supermap_kernels/pose_graph.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <utility>

namespace py = pybind11;
namespace sk = supermap_kernels;

namespace {

sk::PoseSample read_pose(py::handle transform) {
  const auto p = transform.attr("translation");
  const auto q = transform.attr("rotation");
  return {{p.attr("x").cast<double>(), p.attr("y").cast<double>(), p.attr("z").cast<double>()},
          {q.attr("x").cast<double>(), q.attr("y").cast<double>(), q.attr("z").cast<double>(),
           q.attr("w").cast<double>()}};
}

py::dict decode_corrections(const std::vector<std::pair<double, std::int64_t>>& starts,
                            const py::sequence& keyframes) {
  if (py::len(keyframes) > sk::max_correction_keyframes) {
    throw py::value_error("pose graph keyframe capacity exceeded");
  }
  std::vector<sk::OdometrySession> sessions;
  sessions.reserve(starts.size());
  for (const auto& s : starts) sessions.push_back({s.first, s.second});
  std::vector<sk::CorrectionKeyframe> frames;
  frames.reserve(py::len(keyframes));
  for (auto frame : keyframes) {
    const auto stamp = frame.attr("stamp");
    const double time = stamp.attr("sec").cast<std::int64_t>()
                      + stamp.attr("nanosec").cast<std::int64_t>() * 1e-9;
    frames.push_back({frame.attr("session").cast<std::int64_t>(), time,
                      read_pose(frame.attr("map_from_odometry"))});
  }
  std::vector<sk::CorrectionTrack> tracks;
  {
    py::gil_scoped_release release;
    tracks = sk::decode_corrections(sessions, frames);
  }
  py::dict result;
  for (const auto& track : tracks) {
    const auto count = static_cast<py::ssize_t>(track.times.size());
    py::array_t<double> times(count);
    py::array_t<double> poses({count, py::ssize_t(4), py::ssize_t(4)});
    std::memcpy(times.mutable_data(), track.times.data(), count * sizeof(double));
    static_assert(sizeof(sk::Transform4d) == 16 * sizeof(double));
    std::memcpy(poses.mutable_data(), track.poses.data(), count * sizeof(sk::Transform4d));
    result[py::int_(track.session)] = py::make_tuple(std::move(times), std::move(poses));
  }
  return result;
}

}  // namespace

void bind_pose_graph(py::module_& m) {
  m.def("is_rigid_transform", [](py::array_t<double, py::array::c_style | py::array::forcecast> a) {
    if (a.ndim() != 2 || a.shape(0) != 4 || a.shape(1) != 4) return false;
    sk::Transform4d t;
    std::memcpy(t.data(), a.data(), sizeof(t));
    return sk::is_rigid_transform(t);
  });
  m.def("explicit_transform", [](py::handle transform) {
    const auto t = sk::explicit_transform(read_pose(transform));
    py::array_t<double> out({4, 4});
    std::memcpy(out.mutable_data(), t.data(), sizeof(t));
    return out;
  });
  m.def("decode_corrections", &decode_corrections, py::arg("starts"), py::arg("keyframes"));
}
