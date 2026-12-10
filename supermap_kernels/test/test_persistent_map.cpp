#include "supermap_kernels/persistent_map.hpp"
#include <limits>
#include <stdexcept>

int main() {
  using namespace supermap_kernels;
  const SurfaceOptions opts{.25,.25,.9,.05,16,1,1};
  const double world[]={.03,0,1.,.13,0,1.,.14,0,1.};
  auto first=advance_persistent_map(nullptr,world,3,.1,10,opts,true,10,1.,2.,1);
  if(first.state->size()!=2||first.state->input_map!=std::vector<std::int64_t>{0,1,1}||
      first.state->captures!=std::vector<std::int64_t>{10,10})return 1;
  first.state->semantic[0]=7;first.state->confidence[0]=.8f;first.state->label_stamp[0]=1.;
  const double second_world[]={.03,0,1.,.23,0,1.};
  auto second=advance_persistent_map(first.state,second_world,2,.1,10,opts,true,11,2.,2.,first.state->next_region);
  if(second.state->size()!=3||second.state->semantic!=std::vector<std::int32_t>{7,0,0}||
      second.state->captures!=std::vector<std::int64_t>{11,10,11}||
      second.state->confidence[0]!=.8f||first.state->captures[0]!=10)return 2;
  auto expired=advance_persistent_map(second.state,nullptr,0,.1,10,opts,true,12,4.,2.,second.state->next_region);
  if(expired.state->graph!=second.state->graph||expired.state->semantic[0]!=0||
      expired.state->label_stamp[0]!=1.||second.state->semantic[0]!=7)return 3;
  try{
    advance_persistent_map(second.state,second_world,2,.1,2,opts,true,12,3.,2.,second.state->next_region);
    return 4;
  }catch(const std::invalid_argument&){}
  try{
    advance_persistent_map(second.state,second_world,2,.1,10,opts,true,12,1.,2.,second.state->next_region);
    return 5;
  }catch(const std::invalid_argument&){}
  auto corrected=adopt_persistent_map(second.state->graph,
      std::vector<std::int64_t>(second.state->cells),std::vector<std::int64_t>(second.state->captures),
      std::vector<std::int32_t>(second.state->regions),std::vector<std::int32_t>(second.state->semantic),
      std::vector<float>(second.state->confidence),std::vector<double>(second.state->label_stamp),
      std::vector<std::int64_t>(second.state->input_map),second.state->next_region,second.state->stamp);
  if(corrected->graph!=second.state->graph||corrected->semantic!=second.state->semantic||!corrected->storage_bytes())return 6;
  try{
    adopt_persistent_map(second.state->graph,{}, {}, {}, {}, {}, {}, {},1,1.);
    return 7;
  }catch(const std::invalid_argument&){}
  return 0;
}
