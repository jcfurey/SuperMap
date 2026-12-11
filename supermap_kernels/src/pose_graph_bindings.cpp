#include "supermap_kernels/pose_graph.hpp"
#include "supermap_kernels/point_transform.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <utility>

namespace py = pybind11;
namespace sk = supermap_kernels;

namespace {

using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;

py::object transform_xyz(Doubles points, Doubles transform, bool fused, bool preserve_invalid,
                         bool defer_single) {
  if (points.ndim() != 2 || points.shape(1) != 3 ||
      transform.ndim() != 2 || transform.shape(0) != 4 || transform.shape(1) != 4) {
    throw py::value_error("expected Nx3 points and a 4x4 transform");
  }
  sk::Transform4d t;
  std::memcpy(t.data(), transform.data(), sizeof(t));
  const auto n = points.shape(0);
  py::array_t<double> result({n, py::ssize_t(3)});
  std::size_t count;
  {
    py::gil_scoped_release release;
    count = sk::transform_xyz(points.data(), n, t, fused ? sk::DotMode::Fused : sk::DotMode::Separate,
                              preserve_invalid, result.mutable_data());
  }
  // A single row selects GEMV instead of GEMM in NumPy. Let the caller
  // use the original one-row expression for that distinct reduction.
  if (defer_single && count == 1) return py::none();
  return result;
}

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
  m.def("transform_xyz", &transform_xyz, py::arg("points"), py::arg("transform"),
        py::arg("fused"), py::arg("preserve_invalid"), py::arg("defer_single") = false);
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
