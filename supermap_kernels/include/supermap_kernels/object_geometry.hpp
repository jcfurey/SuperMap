#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace supermap_kernels {

// Compact row-major real depth samples, before the caller's existing
// deterministic NumPy subsampling policy. Strides are in elements.
struct ObjectDepthSamples {
  std::vector<std::int64_t> u,v;
  std::vector<double> z;
};
ObjectDepthSamples collect_object_depth(const double* depth,const bool* mask,
    std::size_t height,std::size_t width,std::ptrdiff_t depth_row,std::ptrdiff_t depth_col,
    std::ptrdiff_t mask_row,std::ptrdiff_t mask_col,std::int64_t origin_u,std::int64_t origin_v,
    double mad_factor,double min_tolerance);
std::vector<double> lift_object_depth(const std::int64_t* u,const std::int64_t* v,const double* z,
    std::size_t n,double fx,double fy,double cx,double cy,double k01=0.,double k10=0.);

std::vector<std::int64_t> object_voxel_indices(const double* points,std::size_t n,double voxel_size);
bool object_has_distinct_voxels(const double* points,std::size_t n,double voxel_size,std::size_t minimum);
std::vector<std::uint8_t> object_dominant_component(const double* points,std::size_t n,double voxel_size);
std::array<double,6> object_bounds(const double* points,std::size_t n,double trim_percentile);
std::vector<std::uint8_t> object_radius_hits(const double* reference,std::size_t nr,
    const double* query,std::size_t nq,double radius);

// Staged aligned records in original (existing first, then new) order.
// The caller keeps the original instance-ID-seeded cap sampling policy.
struct ObjectPointRecords {
  std::vector<double> points,log_odds,membership,support;
  std::vector<std::int64_t> captures;
  std::size_t existing_count=0;
};
ObjectPointRecords fuse_object_records(const double* points,const double* log_odds,
    const double* membership,const double* support,const std::int64_t* captures,std::size_t old_count,
    const double* incoming,std::size_t incoming_count,double voxel_size,std::int64_t capture_id,bool track_support);

// Preserve NumPy's calibrated projection arithmetic upstream. Native
// classification owns rounded pixels, read/unknown distinction, strict
// residual gates and the conservative nearest-depth contradiction window.
struct ObjectClassification {
  std::vector<std::int64_t> states,pixels;
  std::vector<double> delta;
};
ObjectClassification classify_object_projection(const double* pixels,const double* projected_depth,
    std::size_t n,const double* depth,std::size_t height,std::size_t width,double tau,int window);

std::vector<double> object_box_iou_matrix(const double* a,std::size_t na,const double* b,
    std::size_t nb,int dimensions);
struct ObjectCandidates {
  std::vector<double> iou;
  std::vector<std::uint8_t> admissible;
};
ObjectCandidates object_3d_candidates(const double* objects,std::size_t no,const double* detections,
    std::size_t nd,const bool* compatible,double iou_threshold,double margin);

// Compact row-major association candidates, built from a CSR list of
// compatible labels at each object row and one label code per detection.
// Detection code -1 means no usable measured box. Only admissible pairs
// are returned, without allocating full compatibility/IoU matrices.
struct ObjectCandidatePairs {
  std::vector<std::int64_t> rows,cols;
  std::vector<double> iou;
};
ObjectCandidatePairs object_3d_candidate_pairs(const double* objects,std::size_t no,
    const double* detections,std::size_t nd,const std::int64_t* offsets,
    const std::int64_t* labels,std::size_t nlabels,const std::int64_t* detection_labels,
    double threshold,double margin);

}  // namespace supermap_kernels
