#pragma once

#include <memory>
#include <vector>

#include "slop/qp/active_set.h"
#include "slop/qp/qp_backend.h"

namespace slop {

struct NonconvexQpOptions {
  // Go on from the convex solver's result with the exact Hessian. Otherwise its
  // result is final, and curvature that was added stays in the multipliers.
  bool equality_step = true;
  // The least curvature of the convex QP, relative to the largest entry of the
  // Hessian.
  double min_curvature = 1e-6;
  // The convex solver is an LP solver. It ignores the Hessian, and only guesses
  // the active constraints. Needs the equality step.
  bool starts_with_lp = false;
  // For line searches: d has to be a direction of descent if zero is feasible.
  // The exact Hessian is given up if it does not lead to one.
  bool needs_descent = false;
};

// Finds a local solution of a QP whose Hessian may be indefinite, with a convex
// solver and a dense active-set method.
//
// 1. If the constraints that were active last time still give a solution, that
//    is the answer. This is the usual case near the end of an SQP run.
// 2. Otherwise the convex solver solves a QP with some curvature E added,
//
//      q(d) + 1/2 (d - c)' E (d - c).
//
//    E is as small as possible in the directions that keep the constraints of
//    last time active. In the others it can be large, since c satisfies those
//    constraints. If they are still active, the added term is zero and the
//    answer exact.
// 3. An active-set method with the original Hessian starts from there. Each
//    step solves an equality-constrained QP on the active constraints, or
//    follows a direction of negative curvature to the next constraint.
//
// Everything is dense and factored anew in each step, so this is meant for up
// to a few hundred variables.
class NonconvexQp final : public QpBackend {
 public:
  // `convex` solves the QPs of step 2. If it fails, `fallback` gets a try,
  // unless it is null.
  NonconvexQp(std::unique_ptr<QpBackend> convex,
              std::unique_ptr<QpBackend> fallback,
              const NonconvexQpOptions& options);
  ~NonconvexQp() override;

  absl::Status Setup(const QpProblem& qp) override;
  void Reset() override {
    convex_->Reset();
    if (fallback_ != nullptr) fallback_->Reset();
  }
  // Uses `warm_start` only for its active constraints.
  void Solve(const QpProblem& qp, double tolerance, const QpResult* warm_start,
             QpResult* result) override;

  // About the last call to Solve, for logs. The shift is the most curvature
  // added in the directions that E should leave alone.
  double shift() const override { return shift_; }
  bool used_convex_solver() const { return used_convex_; }

 private:
  class DenseStep;

  void Load(const QpProblem& qp);
  void Convexify(const QpProblem& qp, double min_curvature);
  // Returns whether the active-set method can start from the result, whose
  // status may be kIterationLimit. Without that method, whether it is solved.
  bool SolveConvex(const QpProblem& qp, double tolerance, QpResult* result);

  std::unique_ptr<QpBackend> convex_;
  std::unique_ptr<QpBackend> fallback_;
  NonconvexQpOptions options_;
  std::unique_ptr<DenseStep> step_;
  std::unique_ptr<ActiveSet> active_set_;

  Eigen::MatrixXd hessian_;  // With the diagonal. Both triangles.
  Eigen::MatrixXd rows_;     // By column: the transpose of A.
  double scale_ = 0.0;       // Of the Hessian.
  bool is_convex_ = false;
  std::vector<Index> redundant_;  // Equality rows that depend on others.
  bool knows_redundant_ = false;

  StoredMatrix convex_hessian_;
  QpProblem convex_problem_;
  Eigen::MatrixXd added_;   // E
  Eigen::VectorXd center_;  // c
  double shift_ = 0.0;
  bool used_convex_ = false;
  int active_set_steps_ = 0;
};

// DAQP inside, with PIQP in reserve.
std::unique_ptr<NonconvexQp> MakeNonconvexQp(const NonconvexQpOptions& options);

}  // namespace slop
