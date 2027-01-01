#pragma once

#include <limits>
#include <string>
#include <vector>

#include "slop/core/timing.h"
#include "slop/core/types.h"
#include "slop/problem/evaluator.h"
#include "slop/problem/trajectory.h"
#include "slop/solver/config.h"

namespace slop {

enum class SolveStatus {
  // All tests and caps pass. Without constraint rows, LevenbergMarquardt also
  // reports it once only roundoff is left of the gradient.
  kConverged,
  kAcceptable,         // Stalled or ended early, but looser tolerances pass.
  kLocallyInfeasible,  // No small step reduces the violation, a hard lower
                       // bound is above its upper bound, or fixed variables
                       // alone violate a row.
  kUnbounded,          // f falls without limit at feasible points.
  kMaxIterations,
  kTimeLimit,
  kStopped,  // By an observer.
  kNumericalFailure,
};

const char* ToString(SolveStatus status);

// Of the original problem, in the user's units. NaN where nothing was computed,
// as when a solve fails at its start.
struct KktResiduals {
  // Largest violation of any hard constraint, bound or dynamics row.
  double primal = std::numeric_limits<double>::quiet_NaN();
  // Largest entry of grad f + J' lambda + z, divided by `scale`.
  double dual = std::numeric_limits<double>::quiet_NaN();
  // Largest product of a multiplier and its distance to the bound, divided by
  // `scale`.
  double complementarity = std::numeric_limits<double>::quiet_NaN();
  // max(100, mean |multiplier|) / 100
  double scale = 1.0;
};

struct SolveStats {
  int iterations = 0;        // Accepted steps, including restoration.
  int outer_iterations = 0;  // Updates of mu, or of rho and the multipliers.
  int restoration_iterations = 0;
  int rejected_steps = 0;
  int corrections = 0;  // Second-order corrections tried.
  EvaluationCounts evaluations;
  int factorizations = 0;
  int linear_solves = 0;  // Includes refinement.
  int qp_iterations = 0;
  double max_regularization = 0.0;  // Largest Hessian shift.
  Timings seconds;  // Of this call to Solve. Solver::Create is not included.
};

struct SolveResult {
  SolveStatus status = SolveStatus::kNumericalFailure;
  // For kNumericalFailure the reason, such as "stage 4, dynamics, row 1 is nan
  // at the guess". For kLocallyInfeasible the bounds that contradict each
  // other, if that is why. Empty otherwise.
  std::string message;
  // Variables and all multipliers. After kLocallyInfeasible the multipliers can
  // be those of the smallest violation, and residuals.dual is then large.
  Trajectory solution;
  // One per stage, nu x nx, by step coordinate. Only from Riccati, and
  // only with SolverConfig::feedback_gains.
  std::vector<Eigen::MatrixXd> gains;
  // With the residuals' losses and the penalties of soft constraints.
  double objective = std::numeric_limits<double>::quiet_NaN();
  KktResiduals residuals;  // Of `solution`.
  SolveStats stats;
  SolverConfig config;  // As run, with Auto replaced.
};

}  // namespace slop
