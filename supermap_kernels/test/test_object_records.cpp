#include "supermap_kernels/object_records.hpp"
#include <cmath>
#include <stdexcept>
#include <vector>
using namespace supermap_kernels;
int main(){
  const double pts[]{0.,0.,2.,.3,0.,2.,.6,0.,2.};
  auto initial=ObjectRecordState::spawn(pts,3,10,true);
  if(initial->size()!=3||initial->storage_bytes()!=3*56)return 1;
  const std::int64_t states[]{0,2,3},pixels[]{1,2,2,1,3,4};
  const bool inside[]{true,false,false};
  ObjectEvidenceOptions opts{2.,-2.,0.,-8.,8.,1.,-1.,8.,-1.,-4.,false,true};
  auto step=initial->evidence(states,pixels,inside,opts);
  if(step.confirmed!=1||step.seen_through!=1||step.unread!=1||step.contradicted!=1||step.removed!=1||
     step.state->size()!=2||step.state->captures()->data()[1]!=10||step.state->points()->data()[3]!=.6)return 2;
  if(initial->size()!=3||initial->log_odds()->data()[0]!=0.)return 3;
  auto fused=step.state->fuse(pts,3,.1,11,true);
  if(fused->size()!=3||fused->existing_count()!=2||fused->captures()->data()[2]!=11)return 4;
  const bool hit[]{true,false,true},seen[]{true,true,true};
  auto support=fused->reinforce(hit,seen,.5,4.,.7);
  if(support.removed!=1||support.state->size()!=2)return 5;
  auto corrected=support.state->replace_points(support.state->points()->data(),2);
  const auto shared=corrected->shares(*support.state);
  if(shared[0]||!shared[1]||!shared[4])return 6;
  auto merged=corrected->merge(*initial,.1,true);
  if(merged->size()!=3||merged->support()->data()[0]!=2.||merged->captures()->data()[0]!=10)return 7;
  try{const std::int64_t wrong[]{5};merged->subset(wrong,1,true);return 8;}
  catch(const std::invalid_argument&){}
  auto retained=merged->points();
  merged.reset();
  if(retained->size()!=9||retained->data()[0]!=0.)return 9;
  auto clear=corrected->clear_captures();
  if(clear->captures()->size()||!clear->shares(*corrected)[0])return 10;
  return 0;
}
