#include "supermap_kernels/dense_output.hpp"
#include "supermap_kernels/camera_annotation.hpp"
#include "binding_arrays.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace sk = supermap_kernels;
namespace {
using sk::bindings::Array;
using sk::bindings::vector_array;
using Ids = Array<std::int32_t>;
using Doubles = Array<double>;
using Indices = Array<std::int64_t>;

py::object mask_evidence(const Doubles& world, const Indices& mapping, std::size_t voxels,
                         const Indices& index, const Indices& v, const Indices& u,
                         const Doubles& depth, const Array<bool>& visible, const py::object& membership,
                         const py::list& detections, const Doubles& center, std::int64_t width,
                         std::int64_t height, std::int64_t margin, double clearance, double slope,
                         double gap, double gap_ratio, std::size_t minimum) {
  const auto n = index.size();
  if (world.ndim()!=2 || world.shape(1)!=3 || mapping.ndim()!=1 || mapping.size()!=world.shape(0) ||
      center.ndim()!=1 || center.size()!=3 || index.ndim()!=1 || v.ndim()!=1 || u.ndim()!=1 ||
      depth.ndim()!=1 || visible.ndim()!=1 || v.size()!=n || u.size()!=n || depth.size()!=n || visible.size()!=n) {
    throw py::value_error("expected aligned XYZ, projections and three camera coordinates");
  }
  const bool packed = !membership.is_none();
  Array<std::uint64_t> bits;
  if (packed) {
    bits = py::cast<Array<std::uint64_t>>(membership);
    if (bits.ndim()!=1 || bits.size()!=n) throw py::value_error("misaligned mask membership");
  }
  std::vector<Array<bool>> masks;
  std::vector<sk::MaskDetection> rows;
  rows.reserve(detections.size());
  for (auto obj : detections) {
    const auto record = py::cast<py::tuple>(obj);
    if (record.size()!=5) throw py::value_error("invalid mask detection record");
    sk::MaskDetection d{py::cast<std::size_t>(record[0]),py::cast<std::int32_t>(record[1]),
                        py::cast<float>(record[2]),nullptr,std::nullopt};
    if (!packed) {
      const auto& mask = masks.emplace_back(py::cast<Array<bool>>(record[3]));
      if (mask.ndim()!=2 || mask.shape(0)!=height || mask.shape(1)!=width) {
        throw py::value_error("mask must match camera dimensions");
      }
      d.mask = reinterpret_cast<const std::uint8_t*>(mask.data());
    }
    if (!record[4].is_none()) d.ground_bounds = py::cast<std::array<std::int64_t,4>>(record[4]);
    rows.push_back(d);
  }
  const sk::ProjectionView view{index.data(),v.data(),u.data(),depth.data(),visible.data(),
                                packed ? bits.data() : nullptr,static_cast<std::size_t>(n)};
  std::optional<sk::MaskEvidence> out;
  {
    py::gil_scoped_release release;
    out = sk::camera_mask_evidence(world.data(),mapping.data(),mapping.size(),voxels,view,
                                  rows,center.data(),{width,height,margin,clearance,slope,gap,gap_ratio,minimum});
  }
  if (!out) return py::none();
  return py::make_tuple(vector_array(std::move(out->evidence.voxel)),vector_array(std::move(out->evidence.label)),
                        vector_array(std::move(out->evidence.confidence)),vector_array(std::move(out->visible)));
}

sk::VoxelLabels labels(const Ids& regions, const Ids& semantic, const Array<float>& confidence,
                       const Doubles& stamp, py::ssize_t n) {
  if (regions.ndim()!=1 || semantic.ndim()!=1 || confidence.ndim()!=1 || stamp.ndim()!=1 ||
      regions.size()!=n || semantic.size()!=n || confidence.size()!=n || stamp.size()!=n) {
    throw py::value_error("expected aligned voxel labels");
  }
  return {regions.data(),semantic.data(),confidence.data(),stamp.data(),static_cast<std::size_t>(n)};
}

py::tuple dense_output(const Doubles& xyz, const Ids& regions, const Ids& semantic,
                       const Array<float>& confidence, const Doubles& stamp,
                       const Array<std::int64_t>& input_map, const Array<bool>& visible,
                       std::optional<double> camera_stamp, double radius, int workers) {
  if (xyz.ndim()!=2 || xyz.shape(1)!=3 || input_map.ndim()!=1 ||
      visible.ndim()!=1 || input_map.size()!=visible.size()) {
    throw py::value_error("expected XYZ (M,3), voxel indices (N,) and visibility (N,)");
  }
  const auto view = labels(regions,semantic,confidence,stamp,xyz.shape(0));
  sk::DenseOutput out;
  {
    py::gil_scoped_release release;
    out = sk::dense_output(xyz.data(),view,input_map.data(),visible.data(),input_map.size(),
                           camera_stamp,radius,workers);
  }
  return py::make_tuple(vector_array(std::move(out.valid)),vector_array(std::move(out.regions)),
                        vector_array(std::move(out.input.semantic)),vector_array(std::move(out.input.confidence)),
                        vector_array(std::move(out.input.source)),vector_array(std::move(out.voxels.semantic)),
                        vector_array(std::move(out.voxels.confidence)),vector_array(std::move(out.voxels.source)),
                        out.valid_count,out.region_count,out.visible_count,out.direct,out.retained,out.propagated);
}
}  // namespace

void bind_dense_output(py::module_& m) {
  m.def("dense_output",&dense_output);
  m.def("camera_mask_evidence",&mask_evidence);
  m.def("reconcile_registered",[](const Array<std::int64_t>& old_cells, const Ids& old_regions,
      const Ids& old_semantic, const Array<float>& old_confidence, const Doubles& old_stamp,
      std::int64_t next_region, const Array<std::int64_t>& cells, const Ids& components,
      const Ids& semantic, const Array<float>& confidence, const Doubles& label_stamp,
      const Ids& vocabulary, double stamp, double ttl) {
    if (old_cells.ndim()!=2 || old_cells.shape(1)!=3 || cells.ndim()!=2 ||
        cells.shape(1)!=3 || vocabulary.ndim()!=1) {
      throw py::value_error("expected cells (N,3) and vocabulary map (L,)");
    }
    const auto previous = labels(old_regions,old_semantic,old_confidence,old_stamp,old_cells.shape(0));
    const auto current = labels(components,semantic,confidence,label_stamp,cells.shape(0));
    sk::RegisteredLabels out;
    {
      py::gil_scoped_release release;
      out = sk::reconcile_registered(old_cells.data(),previous,cells.data(),current,vocabulary.data(),
                                     vocabulary.size(),next_region,stamp,ttl);
    }
    return py::make_tuple(vector_array(std::move(out.regions)),vector_array(std::move(out.semantic)),
                          vector_array(std::move(out.confidence)),vector_array(std::move(out.stamp)),out.next_region);
  });
}
