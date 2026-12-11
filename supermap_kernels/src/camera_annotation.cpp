#include "supermap_kernels/camera_annotation.hpp"
#include "pinhole_math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace supermap_kernels {

CameraProjection project_annotation_cpu(const double* xyz, const std::int64_t* input_map,
                                        std::size_t points, const PinholeCamera& camera,
                                        double radius_m, std::int64_t max_px,
                                        double tolerance, double gap_m) {
  validate_pinhole_camera(camera);
  const auto max = std::numeric_limits<std::size_t>::max();
  if ((points && (!xyz || !input_map)) || points > max/(3*sizeof(double)) ||
      !std::isfinite(radius_m) || radius_m < 0 || max_px < 0 ||
      !std::isfinite(tolerance) || tolerance < 0 || !std::isfinite(gap_m) || gap_m < 0) {
    throw std::invalid_argument("invalid annotation inputs or visibility configuration");
  }
  const std::int64_t width = camera.width, height = camera.height;
  const auto pixels = static_cast<std::uint64_t>(width)*static_cast<std::uint64_t>(height);
  if (pixels > max/sizeof(double)) throw std::invalid_argument("annotation image size overflow");
  CameraProjection result;
  for (std::size_t i = 0; i < points; ++i) {
    if (input_map[i] < 0) continue;
    std::int32_t u,v;
    double depth;
    detail::project_one(xyz+3*i, camera, u, v, depth);
    if (u < 0) continue;
    result.index.push_back(static_cast<std::int64_t>(i));
    result.u.push_back(u); result.v.push_back(v); result.depth.push_back(depth);
  }
  const auto n = result.index.size();
  if (n == 0) return result;
  // One image buffer, instead of creating one nearest and one footprint image.
  // First save each point's unsplatted nearest depth; then lower the same
  // buffer with footprints (each includes the original centre pixel).
  std::vector<double> image(static_cast<std::size_t>(pixels), std::numeric_limits<double>::infinity());
  const auto pixel = [&](std::size_t i) { return static_cast<std::size_t>(result.v[i]*width+result.u[i]); };
  for (std::size_t i = 0; i < n; ++i) image[pixel(i)] = std::min(image[pixel(i)], result.depth[i]);
  result.nearest.resize(n); result.visible.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    result.nearest[i] = image[pixel(i)];
    result.visible[i] = result.depth[i] <= result.nearest[i]+tolerance;
  }
  if (radius_m > 0) {
    const double scale = std::max(camera.fx,camera.fy)*radius_m;
    const auto limit = std::min(max_px, std::max(width,height));
    for (std::size_t i = 0; i < n; ++i) {
      const auto radius = static_cast<std::int64_t>(std::min(std::floor(scale/result.depth[i]+.5),static_cast<double>(limit)));
      if (radius == 0) continue;  // centre already contributed to image
      const auto x0 = std::max<std::int64_t>(result.u[i]-radius,0), x1 = std::min(result.u[i]+radius,width-1);
      const auto y0 = std::max<std::int64_t>(result.v[i]-radius,0), y1 = std::min(result.v[i]+radius,height-1);
      for (auto y = y0; y <= y1; ++y) {
        auto* row = image.data()+y*width;
        for (auto x = x0; x <= x1; ++x) row[x] = std::min(row[x],result.depth[i]);
      }
    }
    const double gap = std::max(tolerance,gap_m);
    for (std::size_t i = 0; i < n; ++i) result.visible[i] &= result.depth[i] <= image[pixel(i)]+gap;
  }
  return result;
}

VoxelEvidence reduce_voxel_evidence(const std::int64_t* map_index,const std::int32_t* labels,
                                    const float* scores,std::size_t points,std::size_t voxels) {
  if (points && (!map_index || !labels || !scores)) throw std::invalid_argument("invalid evidence buffers");
  struct Entry { std::int64_t voxel; std::int32_t label; float score; };
  std::vector<Entry> entries;
  for (std::size_t i=0;i<points;++i) {
    if (labels[i]<=0) continue;
    if (map_index[i]<0 || static_cast<std::uint64_t>(map_index[i])>=voxels ||
        !std::isfinite(scores[i]) || scores[i]<0 || scores[i]>1)
      throw std::invalid_argument("invalid mapped voxel evidence");
    entries.push_back({map_index[i],labels[i],scores[i]});
  }
  std::stable_sort(entries.begin(),entries.end(),[](const Entry& a,const Entry& b){return a.voxel<b.voxel;});
  VoxelEvidence result;
  for (std::size_t i=0;i<entries.size();) {
    const auto first=entries[i];
    float best=first.score;
    bool conflict=false;
    auto j=i+1;
    for (;j<entries.size() && entries[j].voxel==first.voxel;++j) {
      conflict|=entries[j].label!=first.label;
      if (entries[j].score>=best) best=entries[j].score;
    }
    if (!conflict) {result.voxel.push_back(first.voxel);result.label.push_back(first.label);result.confidence.push_back(best);}
    i=j;
  }
  return result;
}

CameraUpdates fuse_camera_evidence(const std::vector<CameraObservation>& cameras,
                                   std::size_t voxels, const double* previous_stamps) {
  constexpr std::size_t max_views = 32;
  if (cameras.size() > max_views) throw std::invalid_argument("at most 32 cameras");
  for (const auto& c : cameras) {
    if ((c.count && (!c.voxels || !c.labels || !c.confidence)) ||
        !std::isfinite(c.stamp) || !(c.reliability >= 0.f && c.reliability <= 1.f)) {
      throw std::invalid_argument("invalid camera metadata");
    }
  }
  struct Vote {
    std::int32_t label;
    float mass, confidence;
    double stamp;
    std::uint32_t sources;
  };
  std::array<std::size_t, max_views> cursor{};
  std::array<Vote, max_views> votes;
  CameraUpdates result;
  for (;;) {
    std::int64_t voxel = std::numeric_limits<std::int64_t>::max();
    bool found = false;
    for (std::size_t i = 0; i < cameras.size(); ++i) {
      const auto& c = cameras[i];
      if (cursor[i] < c.count) {
        found = true;
        voxel = std::min(voxel, c.voxels[cursor[i]]);
      }
    }
    if (!found) break;
    if (voxel < 0 || static_cast<std::uint64_t>(voxel) >= voxels) {
      throw std::invalid_argument("camera voxel out of range");
    }
    std::size_t count = 0;
    for (std::size_t i = 0; i < cameras.size(); ++i) {
      const auto& c = cameras[i];
      const auto j = cursor[i];
      if (j == c.count || c.voxels[j] != voxel) continue;
      ++cursor[i];
      const auto label = c.labels[j];
      const float score = c.confidence[j];
      if ((j && c.voxels[j-1] >= voxel) || label <= 0 || !(score >= 0.f && score <= 1.f)) {
        throw std::invalid_argument("expected sorted unique valid voxel evidence");
      }
      const float weight = score*c.reliability;
      if (!(weight > 0.f)) continue;
      // Distinct labels retain the order of their first positive vote.
      // Sum in camera order and take the first maximum on an exact tie.
      std::size_t slot = 0;
      while (slot < count && votes[slot].label != label) ++slot;
      if (slot == count) votes[count++] = {label, 0.f, 0.f, c.stamp, 0};
      auto& vote = votes[slot];
      vote.mass += weight;
      vote.confidence = std::max(vote.confidence, score);
      vote.stamp = std::max(vote.stamp, c.stamp);
      vote.sources |= std::uint32_t{1} << i;
    }
    if (!count) continue;
    const auto& best = *std::max_element(votes.begin(), votes.begin()+count,
        [](const Vote& a, const Vote& b) { return a.mass < b.mass; });
    if (previous_stamps && !(best.stamp >= previous_stamps[voxel])) continue;
    result.evidence.voxel.push_back(voxel);
    result.evidence.label.push_back(best.label);
    result.evidence.confidence.push_back(best.confidence);
    result.stamps.push_back(best.stamp);
    result.sources.push_back(best.sources);
  }
  return result;
}

void vote_camera_labels_cpu(const std::int32_t* labels, const float* weights,
                            std::size_t cameras, std::size_t points, std::int32_t unknown,
                            std::int32_t* winner, float* best, std::uint32_t* sources) {
  if (cameras > 4 || points > std::numeric_limits<std::size_t>::max()/sizeof(float)/4 ||
      (points && (!winner || !best || !sources || (cameras && (!labels || !weights))))) {
    throw std::invalid_argument("invalid four-camera voting buffers");
  }
  for (std::size_t p = 0; p < points; ++p) {
    std::int32_t chosen = unknown;
    float score = 0.f;
    std::uint32_t source = 0;
    for (std::size_t i = 0; i < cameras; ++i) {
      const auto label = labels[i*points+p];
      if (label == unknown || !(weights[i*points+p] > 0) || !std::isfinite(weights[i*points+p])) continue;
      float sum = 0.f;
      std::uint32_t bits = 0;
      for (std::size_t j = 0; j < cameras; ++j) {
        const auto k = j*points+p;
        if (labels[k] == label && weights[k] > 0 && std::isfinite(weights[k])) {
          sum += weights[k];
          bits |= std::uint32_t{1} << j;
        }
      }
      if (sum > score) { chosen = label; score = sum; source = bits; }
    }
    winner[p] = chosen; best[p] = score; sources[p] = source;
  }
}

}  // namespace supermap_kernels
