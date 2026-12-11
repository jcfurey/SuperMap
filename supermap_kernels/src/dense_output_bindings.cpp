#include "supermap_kernels/dense_output.hpp"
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
