// The variables and steps of every algorithm, with one sign convention.

#pragma once

#include "slop/core/types.h"
#include "slop/linalg/kkt.h"
#include "slop/problem/evaluator.h"
#include "slop/problem/problem_info.h"

namespace slop {

// Every row is written as an equation with residual
//
//   r = c(x) - slack - above + below
//
// `slack` is the point of [row_lower, row_upper] that c is compared with:
//   equality                 the bound, always
//   barrier inequality       a variable, strictly inside
//   any other inequality     the projection of c onto the interval, or of
//                            c + lambda_e / rho for an augmented Lagrangian
//                            with estimate lambda_e. Set by UpdateSlacks.
//   free row                 c itself, so that r = 0
// `above` and `below` are the elastic variables of restoration and soft L1 rows
// with a barrier. They are zero in all other rows.
//
// The Lagrangian of the original problem is
//
//   L = f + lambda' c + (z_upper - z_lower)' x
//
// so a multiplier is positive when an upper bound is active. The inner problem
// adds slacks and elastics, with weight w for the elastics:
//
//   L = f + lambda' r + (z_upper - z_lower)' x
//       + (slack_z_upper - slack_z_lower)' slack
//       + (w - above_z)' above + (w - below_z)' below
//
// The multipliers with _z and z_ in their name are never negative. Entries that
// a method does not use are zero.
struct Iterate {
  Eigen::VectorXd x;  // Points. Size num_points.

  // Size num_rows each.
  Eigen::VectorXd slack;
  Eigen::VectorXd above;
  Eigen::VectorXd below;
  Eigen::VectorXd lambda;
  Eigen::VectorXd slack_z_lower;
  Eigen::VectorXd slack_z_upper;
  Eigen::VectorXd above_z;
  Eigen::VectorXd below_z;

  // Size num_steps each. With a method that has no separate pairs, these are
  // the two halves of one signed multiplier.
  Eigen::VectorXd z_lower;
  Eigen::VectorXd z_upper;

  void Resize(const ProblemInfo& info);  // All zero.

  double Residual(const Values& values, Index i) const {
    return values.rows[i] - slack[i] - above[i] + below[i];
  }
};

// What a step promises for the smooth part of the merit function, phi, and the
// infeasibility, theta. See Measures.
struct StepModel {
  // Directional derivative of phi along the full step.
  double linear = 0.0;
  // d' W d, W being the model's second derivative of phi. Leaves out the
  // convexification shift and LM damping. May be negative.
  double quadratic = 0.0;
  // Theta of the linearized rows after the full step. Zero for Newton steps.
  double infeasibility = 0.0;

  // Predicted decrease of phi at step length alpha.
  double Decrease(double alpha) const {
    return -alpha * linear - 0.5 * alpha * alpha * quadratic;
  }
};

// A full step, as changes of every part of an Iterate.
struct Step {
  Eigen::VectorXd dx;  // Size num_steps.
  Eigen::VectorXd slack;
  Eigen::VectorXd above;
  Eigen::VectorXd below;
  Eigen::VectorXd lambda;
  Eigen::VectorXd slack_z_lower;
  Eigen::VectorXd slack_z_upper;
  Eigen::VectorXd above_z;
  Eigen::VectorXd below_z;
  Eigen::VectorXd z_lower;
  Eigen::VectorXd z_upper;

  // Largest step lengths that keep barrier variables positive. Primal is for x,
  // slack, above, below and lambda; dual for everything with a z.
  double max_primal = 1.0;
  double max_dual = 1.0;

  Eigen::VectorXd jacobian_dx;  // J dx. Size num_rows.
  StepModel model;
  bool at_radius = false;  // Stopped by the trust region.
  double shift = 0.0;      // Convexification used, for logs.
  // Whose last factorization gave the step, or null. Its gains() take time.
  const FeedbackGains* box_gains = nullptr;
  const KktSolver* kkt_solver = nullptr;

  void Resize(const ProblemInfo& info);  // All zero.
};

// The two numbers that step acceptance compares.
struct Measures {
  // phi: the objective with the barrier, augmented Lagrangian and soft penalty
  // terms of the inner problem.
  double objective = 0.0;
  // theta: the sum of |r_i| over exact rows.
  double infeasibility = 0.0;
};

// Exact rows keep a violation of the size of roundoff, and how much depends on
// the linear solver. Decisions must not count a reduction below this as
// progress.
inline constexpr double kNegligibleInfeasibility = 1e-12;

// An iterate with everything known about it.
struct Point {
  Iterate iterate;
  Values values;
  Measures measures;
};

}  // namespace slop
