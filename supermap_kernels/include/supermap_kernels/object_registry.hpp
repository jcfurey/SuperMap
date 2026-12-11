#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace supermap_kernels {

using InstanceId = std::int64_t;
using IdRemap = std::unordered_map<InstanceId,InstanceId>;

InstanceId surviving_id(InstanceId id, const IdRemap& changes);

struct InstanceSlot {
  InstanceId id;
  bool localized;
  bool foreign;   // image-only track owned by another stream
  bool local;     // fresh image track in this stream
};

// One frame's ordered index. Rebuild from the current map at each
// transaction boundary, so external edits and restored maps cannot
// leave a second, stale copy of the object's geometry or lifecycle.
struct InstanceRegistry {
  std::vector<InstanceSlot> live;
  std::vector<InstanceId> retired;
  void append(InstanceId id, bool disappeared, bool localized, bool named_camera,
              std::optional<double> seen, double stamp, double max_age);
};

// The camera token is local to one reconciliation. Payloads are indices
// into the caller's track storage, never pointers to Python objects.
struct CameraRecord {
  InstanceId id;
  std::size_t camera;
  double seen;
  std::size_t payload;
};

struct SourceRecord {
  InstanceId source, id;
  std::size_t camera;
  double seen;
};

struct CameraRegistry {
  std::vector<CameraRecord> tracks;
  std::vector<SourceRecord> sources;
};

// Apply identity changes in event order. Existing track collisions keep
// the newest timestamp, and a tie keeps the first input row. Current
// detections override those entries without changing their position.
CameraRegistry reconcile_registry(const std::unordered_set<InstanceId>& live,
    const CameraRegistry& previous, const IdRemap& merged, const IdRemap& reconciled,
    const std::vector<InstanceId>& ids, const std::vector<std::optional<InstanceId>>& sources,
    std::size_t camera, double stamp, double max_age);

}  // namespace supermap_kernels
