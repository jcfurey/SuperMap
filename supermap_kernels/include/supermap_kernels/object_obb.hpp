#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace supermap_kernels {

// Aligned local covariance normals on a supported object's own voxels.
// No dependence on the independently scheduled dense map.
struct ObjectNormalCloud {
  std::vector<double> normals,planarity;
  std::vector<std::uint8_t> reliable;
  std::vector<std::int32_t> neighbors;
};
ObjectNormalCloud object_surface_normals(const double* points,std::size_t count,
    double radius,int max_neighbors,int min_neighbors,double min_planarity);

// The map frame is explicitly Z-up. This is an observed yaw-oriented
// envelope, NOT a complete physical body or a localization landmark.
struct ObjectObbOptions {
  double voxel_size,trim_percentile,patch_size,patch_vote_cap;
  double min_horizontal,angular_tolerance,min_consensus,min_inlier_fraction;
  std::size_t min_normals,min_patches;
};
enum class ObjectObbStatus:int {
  Valid=0,InsufficientNormals=1,InsufficientPatches=2,AmbiguousDirections=3
};
struct ObjectObb {
  ObjectObbStatus status=ObjectObbStatus::InsufficientNormals;
  std::array<double,3> center{},dimensions{};
  double yaw=0.,consensus=0.,inlier_fraction=0.,angular_rms=0.;
  std::size_t supported_points=0,reliable_normals=0,horizontal_normals=0,patches=0;
  bool valid()const noexcept{return status==ObjectObbStatus::Valid;}
};

// Robust observed bounds in a caller-selected, gravity-aligned yaw basis.
// Output is center xyz followed by local dimensions xyz.
std::array<double,6> gravity_obb_bounds(const double* points,std::size_t count,
    double voxel_size,double trim_percentile,double yaw);

// Sign/orthogonal-axis-invariant robust direction consensus, spatially
// capped patch weights and robust bounds in the estimated local basis.
// previous_yaw chooses only an equivalent axis representative; it cannot
// authorize a fit or smooth away insufficient current normal evidence.
ObjectObb fit_gravity_object_box(const double* points,const double* normals,
    const std::uint8_t* reliable,const double* planarity,const double* weight,
    std::size_t count,const ObjectObbOptions& options,
    double previous_yaw=std::numeric_limits<double>::quiet_NaN());

} // namespace supermap_kernels
