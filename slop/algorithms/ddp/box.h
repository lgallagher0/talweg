#pragma once

#include <vector>

#include "slop/linalg/kkt.h"
#include "slop/problem/problem_info.h"

namespace slop {

// Unlike a linear Riccati factorization the value Hessian depends on the
// linear term through the active set. Process both in one reverse sweep.
class BoxSweep {
 public:
  explicit BoxSweep(const ProblemInfo& info);
  bool Solve(const KktSystem& system, const Eigen::VectorXd& rhs,
             const Eigen::VectorXd& point, Eigen::VectorXd& solution);
  const FeedbackGains& gains() const { return gains_; }

 private:
  struct Stage {
    Eigen::MatrixXd h, value, dynamics, product, factor;
    Eigen::VectorXd g, slope, offset, work, lower, upper, feed, grad, delta,
        trial;
    std::vector<Index> free;
    bool Policy(Eigen::MatrixXd& gain);
  };
  const ProblemInfo& info_;
  std::vector<Stage> stages_;
  FeedbackGains gains_;
};

}  // namespace slop
