#include "talweg/solver/iterate.h"

namespace talweg {

void Iterate::Resize(const ProblemInfo& info) {
  x.setZero(info.num_points);
  for (Eigen::VectorXd* v : {&slack, &above, &below, &lambda, &slack_z_lower,
                             &slack_z_upper, &above_z, &below_z}) {
    v->setZero(info.num_rows);
  }
  z_lower.setZero(info.num_steps);
  z_upper.setZero(info.num_steps);
}

void Step::Resize(const ProblemInfo& info) {
  for (Eigen::VectorXd* v :
       {&slack, &above, &below, &lambda, &slack_z_lower, &slack_z_upper,
        &above_z, &below_z, &jacobian_dx}) {
    v->setZero(info.num_rows);
  }
  dx.setZero(info.num_steps);
  z_lower.setZero(info.num_steps);
  z_upper.setZero(info.num_steps);
}

}  // namespace talweg
