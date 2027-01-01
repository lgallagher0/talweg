#pragma once

#include <vector>

#include "slop/linalg/kkt.h"
#include "slop/problem/problem_info.h"

namespace slop {

// The backward sweep of control-limited DDP (Tassa, Mansard and Todorov, 2014).
// Each stage minimizes its quadratic model over the controls inside of their
// bounds. Which bounds are active depends on the linear term, and the value
// Hessian depends on that. So, unlike in a Riccati factorization, one sweep has
// to compute both, and a new right-hand side needs a new sweep.
class BoxSweep {
 public:
  // `info` must outlive this.
  explicit BoxSweep(const ProblemInfo& info);
  // Solves `system` for dx and the change of lambda, as KktSolver does, but
  // keeps the controls of `point` + dx inside of their bounds. The gains of a
  // control at a bound are zero. Returns false if the controls of a stage have
  // no usable minimizer, as when their Hessian is not positive definite.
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
    bool TwoControlPolicy(Eigen::MatrixXd& gain);
    bool ProjectedNewton(Eigen::MatrixXd& gain);
  };
  const ProblemInfo& info_;
  std::vector<Stage> stages_;
  FeedbackGains gains_;
};

}  // namespace slop
