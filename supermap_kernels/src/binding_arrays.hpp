#pragma once

#include <pybind11/numpy.h>
#include <memory>
#include <utility>
#include <vector>

namespace supermap_kernels::bindings {

template<class T>
using Array = pybind11::array_t<T, pybind11::array::c_style | pybind11::array::forcecast>;

// Give NumPy ownership of the vector and its backing allocation. The
// capsule remains alive through slicing and reshaping of the result.
template<class T>
pybind11::array_t<T> vector_array(std::vector<T>&& values) {
  if (values.empty()) return pybind11::array_t<T>(0);
  auto owned = std::make_unique<std::vector<T>>(std::move(values));
  auto* raw = owned.get();
  pybind11::capsule owner(raw, [](void* p) { delete static_cast<std::vector<T>*>(p); });
  owned.release();
  return pybind11::array_t<T>(static_cast<pybind11::ssize_t>(raw->size()), raw->data(), owner);
}

}  // namespace supermap_kernels::bindings
