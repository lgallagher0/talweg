#pragma once

#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "slop/core/layout.h"
#include "slop/core/types.h"
#include "slop/problem/nlp.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/trajectory.h"

namespace slop {

// An analytic derivative that disagrees with finite differences.
struct DerivativeError {
  // "objective", "constraint clearance", "residual hand", "cost", "dynamics",
  // or one of these followed by "Hessian". For a CustomLoss, "loss of residual
  // hand" is rho' and "slope of the loss of residual hand" is rho''.
  std::string function;
  Index stage = -1;  // -1 for a general Nlp.
  Index row = 0;     // Of the group. For a Hessian, a step coordinate like col.
  Index col = 0;     // Step coordinate, in a stage in the order [x, u, p].
  std::string variable;  // What col is, such as "x[3]", "u[0]" or "|r|^2".
  double analytic = 0.0;
  double numeric = 0.0;
};

// One line, such as
//   stage 4, dynamics, row 1, d/d u[0]: 0.5, but finite differences give -0.5
std::string ToString(const DerivativeError& error);
// One line each.
std::string ToString(const std::vector<DerivativeError>& errors);

// Compares every analytic derivative with finite differences at one point.
// Where a function is only defined on one side of it, they are one-sided.
// Finds forgotten entries, entries outside the sparsity pattern and entries
// that are only written some of the time. Empty means all agree to `tolerance`,
// relative to the larger of 1 and the entry. Hessians of functions without
// analytic first derivatives are only checked to 1e-3. A CustomLoss is checked
// at the residuals of this point, unless they are all zero. Tiny residuals hide
// errors in its slopes, so pick a point where they are not small for the loss.
//
// Meant for small instances: it stores dense matrices. Pick a point where few
// entries happen to be zero.
absl::StatusOr<std::vector<DerivativeError>> CheckDerivatives(
    Nlp& problem, const ConstVectorRef& x, double tolerance = 1e-5);
absl::StatusOr<std::vector<DerivativeError>> CheckDerivatives(
    OcpProblem& problem, const Trajectory& at, double tolerance = 1e-5);

// Finds nonzeros at three random points around x0. Needs a problem with a
// DenseLayout.
//
// In derivatives that the problem writes, every entry that is not exactly 0
// counts. Others are found by moving variables by 1%, and count if a function
// changes by more than roundoff. Entries in branches of user code that were not
// taken are missed, and so are entries whose effect is below 1e-13 of a
// function's value. Check the result.
absl::StatusOr<SparseLayout> DetectSparsity(Nlp& problem,
                                            const ConstVectorRef& x0);

}  // namespace slop
