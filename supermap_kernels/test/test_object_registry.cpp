#include "supermap_kernels/object_registry.hpp"
#include <stdexcept>

int main() {
  using namespace supermap_kernels;
  InstanceRegistry r;
  r.append(4,false,false,true,2.,5.,3.);
  r.append(6,true,true,true,std::nullopt,5.,3.);
  r.append(1,false,false,true,1.,5.,3.);
  r.append(2,false,false,true,std::nullopt,5.,3.);
  if (r.live.size()!=3 || r.live[0].id!=4 || !r.live[0].local || r.live[1].local ||
      r.live[1].foreign || !r.live[2].foreign || r.retired!=std::vector<InstanceId>{6}) return 1;
  CameraRegistry prior{{{1,0,2.,0},{2,0,2.,1},{3,1,4.,2},{4,0,3.,3}},
                       {{11,1,0,2.},{11,3,1,1.},{12,4,0,5.}}};
  const auto next = reconcile_registry({3,6},prior,{{1,2}},{{2,3}},{6},{21},1,5.,3.);
  if (next.tracks.size()!=3 || next.tracks[0].id!=3 || next.tracks[0].payload!=0 ||
      next.tracks[1].payload!=2 || next.tracks[2].id!=6 || next.tracks[2].payload!=4) return 2;
  if (next.sources.size()!=2 || next.sources[0].id!=3 || next.sources[1].source!=21) return 3;
  try {
    surviving_id(1,{{1,2},{2,1}});
    return 4;
  } catch (const std::invalid_argument&) {}
  return 0;
}
