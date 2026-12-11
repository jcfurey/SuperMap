#include "supermap_kernels/camera_annotation.hpp"
#include "supermap_kernels/ground_plane.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace supermap_kernels {
namespace {
using Rows = std::vector<std::size_t>;

// Retain the nearest supported layer. In the absence of a supported
// layer, preserve the first one. Each gap is relative to its near side.
void select_layer(Rows& selected, const double* depth, const MaskPolicy& policy) {
  if (policy.gap<=0 || selected.size()<2) return;
  std::sort(selected.begin(),selected.end(),[&](auto i,auto j) { return depth[i]<depth[j]; });
  std::size_t start = 0, first_end = 0;
  for (std::size_t end=1; end<=selected.size(); ++end) {
    const double previous = depth[selected[end-1]];
    if (end<selected.size() && depth[selected[end]]-previous <=
        std::max(policy.gap,policy.gap_ratio*previous)) continue;
    if (!start) first_end = end;
    if (end-start>=policy.minimum) {
      if (start) std::copy(selected.begin()+start,selected.begin()+end,selected.begin());
      selected.resize(end-start);
      return;
    }
    start = end;
  }
  selected.resize(first_end);
}

bool remove_ground(Rows& selected, const Rows& visible, const double* xyz, const ProjectionView& v,
                   const double* center, const std::array<std::int64_t,4>& bounds,
                   const MaskPolicy& p, std::vector<double>& context, Rows& above) {
  const auto margin = std::min(p.margin,std::max(p.width,p.height));
  const auto [y0,y1,x0,x1] = bounds;
  if (x0<0 || x0>x1 || x1>p.width || y0<0 || y0>y1 || y1>p.height) {
    throw std::invalid_argument("invalid ground context bounds");
  }
  context.clear();
  for (auto i : visible) {
    if (v.u[i]<x0-margin || v.u[i]>=x1+margin || v.v[i]<y0-margin || v.v[i]>=y1+margin) continue;
    const auto* point = xyz+3*v.index[i];
    context.insert(context.end(),point,point+3);
  }
  const auto fit = fit_ground_plane(context.data(),context.size()/3,p.clearance,p.max_slope,.5,3);
  if (fit.status==GroundStatus::OutOfRange) return false;
  if (fit.status!=GroundStatus::Fitted) return true;
  const auto& plane = fit.plane;
  const auto slope = [&](const double* a) { return a[0]*plane[0]+a[1]*plane[1]; };
  if (center[2]<=slope(center)+plane[2]+p.clearance) return true;
  above.clear();
  for (auto i : selected) {
    const auto* a = xyz+3*v.index[i];
    if (a[2]-slope(a)-plane[2]>=p.clearance) above.push_back(i);
  }
  if (above.size()>=p.minimum) selected.swap(above);
  return true;
}
}  // namespace

std::optional<MaskEvidence> camera_mask_evidence(const double* world, const std::int64_t* mapping,
    std::size_t points, std::size_t voxels, const ProjectionView& v,
    const std::vector<MaskDetection>& detections, const double* center, const MaskPolicy& p) {
  if ((points && (!world || !mapping)) || !center || points>std::numeric_limits<std::size_t>::max()/3 ||
      (v.count && (!v.index || !v.u || !v.v || !v.depth || !v.visible)) ||
      p.width<1 || p.height<1 || std::max(p.width,p.height)>std::numeric_limits<std::int32_t>::max() ||
      p.margin<0 || p.minimum<1 || !(p.gap>=0) || !(p.gap_ratio>=0) ||
      !std::isfinite(p.gap) || !std::isfinite(p.gap_ratio)) {
    throw std::invalid_argument("invalid projected mask inputs");
  }
  MaskEvidence result;
  result.visible.resize(points);
  Rows visible, selected, above;
  visible.reserve(v.count);
  std::vector<std::int64_t> voxel(v.count);
  for (std::size_t i=0; i<v.count; ++i) {
    if (!v.visible[i]) continue;
    const auto row = v.index[i];
    if (row<0 || static_cast<std::size_t>(row)>=points || v.u[i]<0 || v.u[i]>=p.width ||
        v.v[i]<0 || v.v[i]>=p.height || !(v.depth[i]>0.) || !std::isfinite(v.depth[i])) {
      throw std::invalid_argument("invalid visible projection");
    }
    result.visible[row] = 1;
    visible.push_back(i);
    voxel[i] = mapping[row];
  }
  std::vector<std::int32_t> labels(v.count);
  std::vector<float> scores(v.count);
  std::vector<double> context;
  for (const auto& d : detections) {
    if (d.label<=0 || !(d.score>=0 && d.score<=1) || (v.membership ? d.bit>=64 : (!d.mask && v.count))) {
      throw std::invalid_argument("invalid mask detection");
    }
    selected.clear();
    if (v.membership) {
      const auto bit = std::uint64_t{1} << d.bit;
      for (auto i : visible) if (v.membership[i]&bit) selected.push_back(i);
    } else {
      for (auto i : visible) if (d.mask[v.v[i]*p.width+v.u[i]]) selected.push_back(i);
    }
    if (selected.empty()) continue;
    if (d.ground_bounds && !remove_ground(selected,visible,world,v,center,*d.ground_bounds,p,context,above)) {
      return std::nullopt;
    }
    select_layer(selected,v.depth,p);
    for (auto i : selected) {
      if (!labels[i] || labels[i]==d.label) {
        labels[i] = d.label;
        scores[i] = std::max(scores[i],d.score);
      } else {
        labels[i] = -1;  // permanent conflict, even if a third mask agrees
      }
    }
  }
  result.evidence = reduce_voxel_evidence(voxel.data(),labels.data(),scores.data(),v.count,voxels);
  return result;
}
}  // namespace supermap_kernels
