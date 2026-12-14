#include "supermap_kernels/scan_history.hpp"
#ifdef TEST_CUDA
#include "supermap_kernels/cuda_projection.hpp"
#endif

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
  using namespace supermap_kernels;
  HistorySelector selector = nullptr;
#ifdef TEST_CUDA
  if (!cuda_projection_available()) return 77;
  selector = cuda_select_history;
#endif
  const Transform4d identity{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
  const std::int64_t cells[]{-1,0,1, 0,0,1};
  const double cloud[]{-.7,0,1., .9,0.,1., std::numeric_limits<double>::quiet_NaN(),0.,1.};
  const std::int64_t ids[]{0,1};
  const std::int32_t labels[]{1,2};
  const float confidence[]{.8f,.7f};
  const double stamps[]{2.,3.};
  auto pose=identity;
  pose[3]=.8;
  HistoryScan first{cloud,3,pose,identity,10,ids,labels,confidence,stamps,2};
  HistoryScan second{cloud,3,identity,identity,11,ids+1,labels+1,confidence+1,stamps+1,1};
  const auto project=[&](double stamp, double ttl, std::size_t cap) {
    return project_history({first,second},cells,2,1.,cap,DotMode::Separate,stamp,ttl,2,selector);
  };
  auto collided=project(3.,1.,3);
  if (collided.captures!=std::vector<std::int64_t>{11,10,10} ||
      collided.prior!=std::vector<std::int64_t>{0,0,1} ||
      collided.input!=std::vector<std::int64_t>{0,1,-1} ||
      collided.labels!=std::vector<std::int32_t>{0,1,2}) return 1;
  auto expired=project(3.1,1.,3);
  if (expired.labels!=std::vector<std::int32_t>{0,2,2} || expired.captures[1]!=11) return 2;
  try { project(3.,0.,2); return 3; } catch (const std::invalid_argument&) {}
  first.pose=identity;
  auto separated=project(4.,0.,2);
  if (separated.labels!=std::vector<std::int32_t>{1,2} || separated.captures[1]!=10) return 4;
  first.pose[3]=2000000.;
  if (project(4.,0.,4).captures.size()!=4) return 5;
  first.pose[3]=0x1p62;
  try { project(4.,0.,4); return 6; } catch (const std::invalid_argument&) {}

  // Odd-sized batches exercise inactive reduction lanes and cells spanning
  // many tiles. The selector must agree with full-width host reduction.
  for (auto n:{133,1025,49152}) {
    std::vector<double> xyz(3*n);
    for (int i=0;i<n;++i) {
      xyz[3*i]=std::sin(i*.37);
      xyz[3*i+1]=std::cos(i*1.17);
      xyz[3*i+2]=double(i%19)/100.;
    }
    HistoryScan scan{xyz.data(),static_cast<std::size_t>(n),identity,identity,12,
                     ids,labels,confidence,stamps,2};
    for (auto mode:{DotMode::Fused,DotMode::Separate}) {
      auto host=project_history({scan,scan,scan},nullptr,0,.2,1000,mode,3.,0.,1);
      auto actual=project_history({scan,scan,scan},nullptr,0,.2,1000,mode,3.,0.,4,selector);
      if (host.cells!=actual.cells || host.xyz!=actual.xyz || host.labels!=actual.labels ||
          host.input!=actual.input || host.stamps!=actual.stamps) return 7;
    }
  }
  return 0;
}
