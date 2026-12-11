#include "supermap_kernels/object_lifecycle.hpp"

#include <vector>

int main() {
  using namespace supermap_kernels;
  const std::int64_t states[] = {0,0,1,2,3};
  const auto counts = count_evidence(states,5);
  if (counts.first!=2 || counts.second!=1) return 6;
  const LabelBelief prior{{"chair",1.}};
  if (observe_label(prior,"unseen",0.,0.,0.,0.01,0.)!=prior) return 1;
  auto result = prior;
  for (int i=0; i<4; ++i) {
    result = observe_label(result,"stool",0.9,0.85,0.05,1.e-4,1.e-4);
    if (result.size()!=2 || result[0].first!="chair" || (result[1].second>0.5)!=(i==3)) return 2;
  }
  BodyEvidence e{10,.2,.6,0.,.2,-1.5,-1.5,false,false,true,false};
  std::vector<double> odds(84,-1.);
  for (int i=0; i<7; ++i) odds[i]=0.;
  if (assess_body(nullptr,odds.data(),nullptr,25,e)!=BodyAction::Disappear) return 3;
  e.contradicted = 1;
  for (int i=0; i<51; ++i) odds[i]=0.;
  if (assess_body(nullptr,odds.data(),nullptr,84,e)!=BodyAction::Keep) return 4;
  const double xyz[] = {0.,0.,0., 0.2,0.,0., 1.,0.,0.}, membership[] = {0.,0.,-2.};
  e.min_extent_fraction = .5;
  if (assess_body(xyz,odds.data(),membership,3,e)!=BodyAction::Disappear) return 5;
  return 0;
}
