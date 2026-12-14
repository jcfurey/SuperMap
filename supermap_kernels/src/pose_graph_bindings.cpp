#include "supermap_kernels/pose_graph.hpp"
#include "supermap_kernels/point_transform.hpp"
#include "supermap_kernels/voxel_index.hpp"
#include "supermap_kernels/scan_history.hpp"
#include "binding_arrays.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <utility>

namespace py = pybind11;
namespace sk = supermap_kernels;

namespace {

using sk::bindings::Array;
using sk::bindings::vector_array;
using Doubles = Array<double>;

py::tuple project_scan_history(py::list inputs, Array<std::int64_t> old, double size,
                               std::size_t capacity, bool fused, double now, double ttl,
                               int workers, bool cuda) {
  if (old.ndim()!=2 || old.shape(1)!=3) throw py::value_error("expected prior Nx3 cells");
  std::vector<sk::HistoryScan> scans;
  py::list keep;
  for (auto value:inputs) {
    auto row=py::cast<py::tuple>(value);
    if (row.size()!=8) throw py::value_error("invalid scan history record");
    const auto xyz=row[0].cast<Doubles>();
    const auto pose=row[1].cast<Doubles>(), previous=row[2].cast<Doubles>();
    const auto ids=row[4].cast<Array<std::int64_t>>();
    const auto labels=row[5].cast<Array<std::int32_t>>();
    const auto scores=row[6].cast<Array<float>>();
    const auto stamps=row[7].cast<Doubles>();
    if (xyz.ndim()!=2 || xyz.shape(1)!=3 || pose.ndim()!=2 || pose.shape(0)!=4 || pose.shape(1)!=4 ||
        previous.ndim()!=2 || previous.shape(0)!=4 || previous.shape(1)!=4 || ids.ndim()!=1 ||
        labels.ndim()!=1 || scores.ndim()!=1 || stamps.ndim()!=1 || labels.size()!=ids.size() ||
        scores.size()!=ids.size() || stamps.size()!=ids.size())
      throw py::value_error("expected archived Nx3 cloud, 4x4 poses and aligned measurement arrays");
    keep.append(py::make_tuple(xyz,ids,labels,scores,stamps));
    sk::HistoryScan scan{xyz.data(),static_cast<std::size_t>(xyz.shape(0)),{},{},
                         row[3].cast<std::int64_t>(),ids.data(),labels.data(),scores.data(),
                         stamps.data(),static_cast<std::size_t>(ids.size())};
    std::memcpy(scan.pose.data(),pose.data(),sizeof(scan.pose));
    std::memcpy(scan.previous.data(),previous.data(),sizeof(scan.previous));
    scans.push_back(scan);
  }
  sk::HistorySelector select=nullptr;
#ifdef SUPERMAP_HAS_CUDA
  if (cuda) select=sk::cuda_select_history;
#else
  if (cuda) throw py::value_error("CUDA scan history projection unavailable");
#endif
  sk::HistoryProjection result;
  {
    py::gil_scoped_release release;
    result=sk::project_history(scans,old.data(),old.shape(0),size,capacity,
                              fused ? sk::DotMode::Fused : sk::DotMode::Separate,now,ttl,workers,select);
  }
  const auto n=static_cast<py::ssize_t>(result.captures.size());
  return py::make_tuple(vector_array(std::move(result.cells)).reshape({n,py::ssize_t(3)}),
                        vector_array(std::move(result.xyz)).reshape({n,py::ssize_t(3)}),
                        vector_array(std::move(result.captures)),vector_array(std::move(result.labels)),
                        vector_array(std::move(result.confidence)),vector_array(std::move(result.stamps)),
                        vector_array(std::move(result.prior)),vector_array(std::move(result.input)));
}

py::object transform_captures(Doubles points, Array<std::int64_t> ids, const py::dict& deltas,
                              bool fused) {
  if (points.ndim()!=2 || points.shape(1)!=3 || ids.ndim()!=1 || ids.size()!=points.shape(0)) {
    throw py::value_error("expected aligned points and capture IDs");
  }
  sk::CaptureDeltas changes;
  changes.reserve(deltas.size());
  for (auto entry : deltas) {
    const auto t = entry.second.cast<Doubles>();
    if (t.ndim()!=2 || t.shape(0)!=4 || t.shape(1)!=4) throw py::value_error("expected 4x4 delta");
    auto& matrix = changes[entry.first.cast<std::int64_t>()];
    std::memcpy(matrix.data(), t.data(), sizeof(matrix));
  }
  std::vector<double> result;
  std::vector<std::int64_t> singletons;
  {
    py::gil_scoped_release release;
    result = sk::transform_captures(points.data(), ids.data(), ids.size(), changes,
        fused ? sk::DotMode::Fused : sk::DotMode::Separate, &singletons);
  }
  if (result.empty()) return py::none();
  return py::make_tuple(vector_array(std::move(result)).reshape({ids.size(), py::ssize_t(3)}),
                        std::move(singletons));
}

py::tuple rebin_corrected_voxels(Doubles points, Array<float> confidence, Doubles stamps,
                                  Doubles raw, double voxel_size) {
  if (points.ndim()!=2 || points.shape(1)!=3 || raw.ndim()!=2 || raw.shape(1)!=3 ||
      confidence.ndim()!=1 || stamps.ndim()!=1 || points.shape(0)!=confidence.size() ||
      points.shape(0)!=stamps.size()) throw py::value_error("unaligned corrected voxel records");
  sk::CorrectedVoxels result;
  {
    py::gil_scoped_release release;
    result = sk::rebin_corrected_voxels(points.data(), confidence.data(), stamps.data(),
                                        stamps.size(), raw.data(), raw.shape(0), voxel_size);
  }
  const auto count = static_cast<py::ssize_t>(result.winners.size());
  return py::make_tuple(vector_array(std::move(result.cells)).reshape({count, py::ssize_t(3)}),
                        vector_array(std::move(result.winners)), vector_array(std::move(result.input_map)));
}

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
  m.def("project_scan_history", &project_scan_history);
  m.def("transform_captures", &transform_captures);
  m.def("rebin_corrected_voxels", &rebin_corrected_voxels);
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
