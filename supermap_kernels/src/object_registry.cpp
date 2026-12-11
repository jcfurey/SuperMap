#include "supermap_kernels/object_registry.hpp"

#include <stdexcept>

namespace supermap_kernels {

InstanceId surviving_id(InstanceId id, const IdRemap& changes) {
  for (std::size_t step=0; step<=changes.size(); ++step) {
    const auto target = changes.find(id);
    if (target==changes.end() || target->second==id) return id;
    id = target->second;
  }
  throw std::invalid_argument("cyclic instance remap");
}

void InstanceRegistry::append(InstanceId id, bool disappeared, bool localized, bool named_camera,
                              std::optional<double> seen, double stamp, double max_age) {
  if (disappeared) {
    retired.push_back(id);
  } else {
    // An old track still tells us which camera owns a 2D-only instance.
    // It cannot serve as a velocity or association prior after expiry.
    const bool foreign = named_camera && !localized && !seen;
    const bool local = !named_camera || (seen && stamp-*seen<=max_age);
    live.push_back({id,localized,foreign,local});
  }
}

namespace {
struct Key {
  InstanceId id;
  std::size_t camera;
  bool operator==(const Key& other) const { return id==other.id && camera==other.camera; }
};
struct KeyHash {
  std::size_t operator()(const Key& key) const {
    return std::hash<InstanceId>{}(key.id) * 0x9e3779b9u + key.camera;
  }
};
using Positions = std::unordered_map<Key,std::size_t,KeyHash>;
}  // namespace

CameraRegistry reconcile_registry(const std::unordered_set<InstanceId>& live,
    const CameraRegistry& previous, const IdRemap& merged, const IdRemap& reconciled,
    const std::vector<InstanceId>& ids, const std::vector<std::optional<InstanceId>>& sources,
    std::size_t camera, double stamp, double max_age) {
  if (ids.size()!=sources.size()) throw std::invalid_argument("unaligned detection ids and sources");
  const auto resolve = [&](InstanceId id) {
    return surviving_id(surviving_id(id,merged),reconciled);
  };
  CameraRegistry result;
  Positions tracks, hints;
  const auto reserve_tracks = previous.tracks.size()+ids.size();
  const auto reserve_hints = previous.sources.size()+ids.size();
  result.tracks.reserve(reserve_tracks);
  result.sources.reserve(reserve_hints);
  tracks.reserve(reserve_tracks);
  hints.reserve(reserve_hints);
  const auto put_track = [&](CameraRecord record, bool current) {
    if (!live.count(record.id)) return;
    const auto insertion = tracks.emplace(Key{record.id,record.camera},result.tracks.size());
    if (insertion.second) {
      result.tracks.push_back(record);
    } else {
      auto& old = result.tracks[insertion.first->second];
      if (current || old.seen<record.seen) old = record;
    }
  };
  for (auto record : previous.tracks) {
    record.id = resolve(record.id);
    put_track(record,false);
  }
  for (std::size_t i=0; i<ids.size(); ++i) {
    put_track({ids[i],camera,stamp,previous.tracks.size()+i},true);
  }
  const auto put_hint = [&](SourceRecord record) {
    if (!tracks.count({record.id,record.camera})) return;
    const auto insertion = hints.emplace(Key{record.source,record.camera},result.sources.size());
    if (insertion.second) result.sources.push_back(record);
    else result.sources[insertion.first->second] = record;
  };
  for (auto record : previous.sources) {
    if (stamp-record.seen>max_age) continue;
    record.id = resolve(record.id);
    put_hint(record);
  }
  for (std::size_t i=0; i<ids.size(); ++i) {
    if (sources[i]) put_hint({*sources[i],ids[i],camera,stamp});
  }
  return result;
}
}  // namespace supermap_kernels
