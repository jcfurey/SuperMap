#include "supermap_kernels/object_registry.hpp"
#include "binding_arrays.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>

namespace py = pybind11;
namespace sk = supermap_kernels;
namespace {
using Id = sk::InstanceId;
using Doubles = sk::bindings::Array<double>;

py::tuple camera_view(const py::dict& objects, const py::dict& tracks, const py::str& camera,
                      double stamp, double max_age, bool project, const py::object& disappeared) {
  const bool named = py::len(camera)>0;
  const py::str status("status"), points("points_world"), bounds("bbox3d");
  const py::str track("track"), latest("latest_stamp"), identifier("instance_id");
  sk::InstanceRegistry registry;
  registry.live.reserve(objects.size());
  py::list live, local;
  py::set retired;
  for (auto item : objects) {
    const auto obj = item.second;
    const py::object id = obj.attr(identifier);
    if (disappeared.equal(obj.attr(status))) {
      registry.append(py::cast<Id>(id),true,false,named,std::nullopt,stamp,max_age);
      continue;
    }
    const bool localized = py::len(obj.attr(points))>0;
    py::object entry = py::none();
    std::optional<double> seen;
    if (named) {
      auto key = py::make_tuple(id,camera);
      auto* value = PyDict_GetItemWithError(tracks.ptr(),key.ptr());
      if (value) {
        entry = py::reinterpret_borrow<py::object>(value);
        seen = py::cast<double>(entry[py::int_(1)]);
      } else if (PyErr_Occurred()) throw py::error_already_set();
    } else {
      entry = py::make_tuple(obj.attr(track),obj.attr(latest));
    }
    registry.append(py::cast<Id>(id),false,localized,named,seen,stamp,max_age);
    live.append(obj);
    local.append(registry.live.back().local ? entry : py::none());
  }
  for (auto id : registry.retired) retired.add(py::int_(id));
  const auto n = static_cast<py::ssize_t>(registry.live.size());
  py::array_t<bool> foreign(n), localized(n);
  Doubles boxes({project ? n : py::ssize_t{0},py::ssize_t{6}});
  for (py::ssize_t i=0; i<n; ++i) {
    foreign.mutable_data()[i] = registry.live[i].foreign;
    localized.mutable_data()[i] = registry.live[i].localized;
    if (project) {
      auto box = py::cast<Doubles>(live[i].attr(bounds));
      if (box.size()!=6) throw py::value_error("expected six box coordinates");
      std::memcpy(boxes.mutable_data()+6*i,box.data(),6*sizeof(double));
    }
  }
  return py::make_tuple(live,retired,local,foreign,localized,boxes);
}

py::tuple reconcile_tracks(const py::dict& objects, const py::dict& tracks, const py::dict& hints,
                           const sk::IdRemap& merged, const sk::IdRemap& reconciled,
                           const std::vector<Id>& ids, const std::vector<std::optional<Id>>& sources,
                           const py::str& camera, double stamp, double max_age, const py::object& disappeared) {
  const py::str status("status"), track("track");
  std::unordered_set<Id> active;
  active.reserve(objects.size());
  for (auto item : objects) {
    if (!disappeared.equal(item.second.attr(status))) active.insert(py::cast<Id>(item.first));
  }
  // Most frames have no identity changes. Copy the dictionaries once,
  // retaining keys, timestamp tuples and Kalman arrays. Only expired or
  // retired entries and this camera's new detections need rewriting.
  if (merged.empty() && reconciled.empty()) {
    if (ids.size()!=sources.size()) throw py::value_error("unaligned detection ids and sources");
    py::dict updated = tracks.attr("copy")(), associations = hints.attr("copy")();
    for (auto item : tracks) {
      const auto key = py::cast<py::tuple>(item.first);
      if (key.size()!=2) throw py::value_error("invalid camera key");
      if (!active.count(py::cast<Id>(key[0]))) updated.attr("pop")(key);
    }
    for (auto value : ids) {
      if (!active.count(value)) continue;
      const py::int_ id(value);
      updated[py::make_tuple(id,camera)] = py::make_tuple(objects[id].attr(track),stamp);
    }
    for (auto item : hints) {
      const auto key = py::cast<py::tuple>(item.first), entry = py::cast<py::tuple>(item.second);
      if (key.size()!=2 || entry.size()!=2) throw py::value_error("invalid source track");
      if (stamp-py::cast<double>(entry[1])>max_age || !updated.contains(py::make_tuple(entry[0],key[0]))) {
        associations.attr("pop")(key);
      }
    }
    for (std::size_t i=0; i<ids.size(); ++i) {
      if (sources[i] && active.count(ids[i])) {
        associations[py::make_tuple(camera,*sources[i])] = py::make_tuple(ids[i],stamp);
      }
    }
    return py::make_tuple(updated,associations);
  }
  py::dict cameras;
  std::vector<py::object> names, entries;
  const auto token = [&](py::handle name) {
    if (!cameras.contains(name)) {
      cameras[name] = names.size();
      names.push_back(py::reinterpret_borrow<py::object>(name));
    }
    return py::cast<std::size_t>(cameras[name]);
  };
  const auto stream = token(camera);
  sk::CameraRegistry prior;
  prior.tracks.reserve(tracks.size());
  prior.sources.reserve(hints.size());
  entries.reserve(tracks.size());
  for (auto item : tracks) {
    const auto key = py::cast<py::tuple>(item.first), entry = py::cast<py::tuple>(item.second);
    if (key.size()!=2 || entry.size()!=2) throw py::value_error("invalid camera track");
    prior.tracks.push_back({py::cast<Id>(key[0]),token(key[1]),py::cast<double>(entry[1]),entries.size()});
    entries.push_back(entry);
  }
  for (auto item : hints) {
    const auto key = py::cast<py::tuple>(item.first), entry = py::cast<py::tuple>(item.second);
    if (key.size()!=2 || entry.size()!=2) throw py::value_error("invalid source track");
    prior.sources.push_back({py::cast<Id>(key[1]),py::cast<Id>(entry[0]),token(key[0]),py::cast<double>(entry[1])});
  }
  const auto next = sk::reconcile_registry(active,prior,merged,reconciled,ids,sources,stream,stamp,max_age);
  py::dict updated, associations;
  for (const auto& row : next.tracks) {
    const py::int_ id(row.id);
    auto key = py::make_tuple(id,names[row.camera]);
    if (row.payload<entries.size()) updated[key] = entries[row.payload];
    else updated[key] = py::make_tuple(objects[id].attr(track),row.seen);
  }
  for (const auto& row : next.sources) {
    associations[py::make_tuple(names[row.camera],row.source)] = py::make_tuple(row.id,row.seen);
  }
  return py::make_tuple(updated,associations);
}
}  // namespace

void bind_object_registry(py::module_& m) {
  m.def("camera_view",&camera_view);
  m.def("reconcile_tracks",&reconcile_tracks);
  m.def("surviving_ids",[](std::vector<Id> ids,const sk::IdRemap& changes) {
    for (auto& id : ids) id = sk::surviving_id(id,changes);
    return ids;
  });
}
