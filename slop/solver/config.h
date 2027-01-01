// Every algorithm choice. See check_config.h for which combinations work, and
// presets.h for the recommended ones.

#pragma once

#include <map>
#include <string>
#include <variant>
#include <vector>

#include "absl/status/statusor.h"
#include "slop/core/types.h"

namespace slop {

// ---- Curvature: how is the Hessian formed? ----
//
// The Hessian of an objective or cost that is not a sum of squares is used
// whenever the problem supplies it, except with quasi-Newton and zero
// curvature.

// Leaves out the second derivatives of residuals, constraints and dynamics.
struct GaussNewton {
  bool operator==(const GaussNewton&) const = default;
};

enum class HessianFallback {
  kShift,  // Only the Shift.
  // Uses GaussNewton for the step, if the objective has residuals or
  // restoration dropped it. An augmented Lagrangian that starts with
  // multipliers shifts instead: they are close to right, and GaussNewton would
  // leave out the curvature that they weight. Its long steps can then lead to a
  // worse solution.
  kGaussNewton,
  // As kGaussNewton. Without residuals, removes the negative curvature of every
  // stage of an OCP layout, once the smallest shift was not enough.
  kProjection,
};

// Adds the second derivatives of constraints, weighted by their multipliers,
// and of residuals. `dynamics` applies to the dynamics rows of an OCP layout.
// Residuals that do not supply theirs use Gauss-Newton. With all three off this
// is GaussNewton.
//
// Far from a solution the result is often indefinite. `fall_back` says what to
// do for such a step before raising a Shift further. FilterSqp with only
// one to three iterations per control step does best with kGaussNewton. Small
// dense problems in SQP ignore it.
struct ExactHessian {
  bool dynamics = true;
  bool constraints = true;
  bool residuals = true;
  HessianFallback fall_back = HessianFallback::kShift;
  bool operator==(const ExactHessian&) const = default;
};

enum class SecantUpdate { kBfgs, kSr1 };

// Approximates the Hessian of the Lagrangian in full: one matrix with a dense
// layout, one block per stage with an OCP layout.
struct QuasiNewton {
  SecantUpdate update = SecantUpdate::kBfgs;
  bool operator==(const QuasiNewton&) const = default;
};

// As QuasiNewton, but as a low-rank matrix built from the last few steps.
struct LBfgs {
  SecantUpdate update = SecantUpdate::kBfgs;
  int memory = 6;
  bool operator==(const LBfgs&) const = default;
};

// For problems whose solution is a vertex. Needs a TrustRegion.
struct ZeroCurvature {
  bool operator==(const ZeroCurvature&) const = default;
};

using Curvature =
    std::variant<GaussNewton, ExactHessian, QuasiNewton, LBfgs, ZeroCurvature>;

// ---- Mechanism: how is a bad step shortened? ----

struct LineSearch {
  double shrink = 0.5;
  int max_corrections = 4;  // Second-order corrections per step. 0 is off.
  bool operator==(const LineSearch&) const = default;
};

// Limits every entry of the step to the radius.
struct TrustRegion {
  double initial_radius = 10.0;
  double max_radius = 1e20;
  double shrink = 0.5;
  double grow = 2.0;
  int max_corrections = 1;
  bool operator==(const TrustRegion&) const = default;
};

// Adds damping * max(diag(J_r' J_r), floor) to the Hessian, J_r being the
// Jacobian of the residuals.
struct LevenbergMarquardt {
  double initial_damping = 1e-4;
  double min_damping = 1e-16;
  double max_damping = 1e16;
  double floor = 1e-6;
  double min_gain_ratio = 1e-3;  // Smallest actual over predicted decrease.
  bool operator==(const LevenbergMarquardt&) const = default;
};

using Mechanism = std::variant<LineSearch, TrustRegion, LevenbergMarquardt>;

// ---- Acceptance: is the step good enough? ----

struct MeritFunction {
  double armijo = 1e-4;
  // The violation may not exceed this times max(1, the violation at the start).
  // The merit function alone does not ensure that where the objective falls
  // faster than the violation grows.
  double max_infeasibility = 1e4;
  bool operator==(const MeritFunction&) const = default;
};

// Defaults follow Waechter and Biegler (2006). SQP needs others: FilterSqp sets
// all of them, so change single ones there and do not assign a new Filter.
struct Filter {
  double infeasibility_margin = 1e-5;
  double objective_margin = 1e-5;
  double switching_factor = 1.0;
  double switching_infeasibility_power = 1.1;
  double switching_objective_power = 2.3;
  double armijo = 1e-4;
  // Relative to max(1, infeasibility at the start).
  double max_infeasibility = 1e4;
  double min_infeasibility = 1e-4;
  bool operator==(const Filter&) const = default;
};

struct Funnel {
  double shrink = 0.5;
  double margin = 0.9;
  double switching_factor = 0.999;
  double armijo = 1e-4;
  bool operator==(const Funnel&) const = default;
};

using Acceptance = std::variant<MeritFunction, Filter, Funnel>;

// ---- Relaxation: what if no acceptable step exists? ----

struct NoRelaxation {
  bool operator==(const NoRelaxation&) const = default;
};

struct Restoration {
  // Weight sqrt(mu) * proximity of the distance to the starting point.
  double proximity = 1.0;
  // Ends only once the infeasibility is below this share of what it was.
  double required_reduction = 0.9;
  int max_iterations = 1000;
  bool operator==(const Restoration&) const = default;
};

struct Elastic {
  double initial_weight = 100.0;
  double growth = 10.0;
  double max_weight = 1e8;
  bool operator==(const Elastic&) const = default;
};

using Relaxation = std::variant<NoRelaxation, Restoration, Elastic>;

// ---- Step: how is it applied? ----

struct LinearStep {
  bool operator==(const LinearStep&) const = default;
};

// Computes each next state from the dynamics, with the feedback gains.
struct NonlinearRollout {
  // Start from the states of the guess, and close gaps in the dynamics in
  // proportion to the step length, as FDDP does. Otherwise the guess's controls
  // are simulated first, and its states only matter if that diverges.
  bool close_gaps_gradually = false;
  // Solve a box QP for hard control bounds at each backward stage.
  // Other constraints still use the augmented Lagrangian.
  bool box_controls = false;
  bool operator==(const NonlinearRollout&) const = default;
};

using StepApplication = std::variant<LinearStep, NonlinearRollout>;

// ---- Subproblem: what computes the step? ----

// Picked from the layout by Solver::Create: Riccati for OCP, otherwise Ldl. The
// config in the result names what was used.
struct Auto {
  bool operator==(const Auto&) const = default;
};

struct Riccati {
  bool operator==(const Riccati&) const = default;
};

enum class LdlBackend { kAuto, kDense, kMumps };
struct Ldl {
  LdlBackend backend = LdlBackend::kAuto;  // By layout.
  bool operator==(const Ldl&) const = default;
};

enum class CholeskyBackend { kAuto, kDense, kSparse, kSchur };
struct Cholesky {
  CholeskyBackend backend = CholeskyBackend::kAuto;
  bool operator==(const Cholesky&) const = default;
};

enum class QpBackendType {
  kAuto,  // By layout and size.
  kPiqp,
  kDaqp,
  // The interior point method in slop/qp. The default with stages, where it
  // uses Riccati. Without them it is slower than PIQP, but more reliable at a
  // tight tolerance.
  kInterior,
};
struct QpSolver {
  QpBackendType backend = QpBackendType::kAuto;
  // Follow the QP with an equality-constrained step on its active set, using
  // the exact Hessian.
  bool equality_step = true;
  bool operator==(const QpSolver&) const = default;
};

// HiGHS. The LP ignores the curvature; the equality step uses it.
struct LpSolver {
  bool equality_step = false;
  bool operator==(const LpSolver&) const = default;
};

using Subproblem =
    std::variant<Auto, Riccati, Ldl, Cholesky, QpSolver, LpSolver>;

// Whether the subproblem contains the inequalities. The others are linear
// systems.
inline bool IsQpOrLp(const Subproblem& subproblem) {
  return std::holds_alternative<QpSolver>(subproblem) ||
         std::holds_alternative<LpSolver>(subproblem);
}

// ---- Handling: how is a kind of row enforced? ----

struct Exact {
  bool operator==(const Exact&) const = default;
};

struct AugmentedLagrangian {
  // 0 derives it from the problem: how stiff the residuals are along the
  // constraints at the start. For control problems, and without residuals, it
  // is then 10.
  double initial_penalty = 0.0;
  double growth = 10.0;
  double max_penalty = 1e8;
  // Raise the penalty unless an outer iteration cut the violation to this share
  // of the last one.
  double required_reduction = 0.25;
  bool operator==(const AugmentedLagrangian&) const = default;
};

// For inequalities only. Defaults follow Waechter and Biegler (2006), except
// that mu falls faster, which saves a few iterations on most problems. They use
// linear_decrease = 0.2.
struct Barrier {
  double mu0 = 0.1;
  double linear_decrease = 0.1;        // mu <- min(this * mu,
  double superlinear_decrease = 1.5;   //           mu^this)
  double subproblem_tolerance = 10.0;  // Reduce mu at an error of this * mu.
  double min_fraction_to_boundary = 0.99;
  double bound_push = 1e-2;      // Smallest start distance to a bound,
  double bound_fraction = 1e-2;  // also relative to the gap between two.
  bool operator==(const Barrier&) const = default;
};

using Handling = std::variant<Exact, AugmentedLagrangian, Barrier>;

// Whether violations are penalized in the objective, so that steps may leave
// the feasible set.
inline bool IsAugmentedLagrangian(const Handling& handling) {
  return std::holds_alternative<AugmentedLagrangian>(handling);
}

// ---- Convexification: what if the curvature is unusable? ----

// Defaults follow Waechter and Biegler (2006).
struct Shift {
  // The growth while looking for the first shift that works.
  static constexpr double kFirstGrowth = 100.0;

  double initial = 1e-4;
  double growth = 8.0;
  double shrink = 3.0;  // Divides the last one that worked.
  double min = 1e-20;
  double max = 1e40;
  bool operator==(const Shift&) const = default;
};

struct NoConvexification {
  bool operator==(const NoConvexification&) const = default;
};

using Convexification = std::variant<Shift, NoConvexification>;

// ---- Scaling ----

struct NoScaling {
  bool operator==(const NoScaling&) const = default;
};

struct GradientScaling {
  double max_gradient = 100.0;
  bool operator==(const GradientScaling&) const = default;
};

// Typical sizes, all positive. What is left out counts as 1.
struct UserScaling {
  double objective = 1.0;
  std::map<std::string, double> constraints;  // By group name.
  // By step coordinate. Variables themselves are not scaled, since steps of
  // Newton's method do not depend on it. The sizes shape what does: the trust
  // region is |dx_j| <= radius * size_j, and a Hessian shift is divided by
  // size_j^2.
  std::vector<double> variables;
  bool operator==(const UserScaling&) const = default;
};

using Scaling = std::variant<NoScaling, GradientScaling, UserScaling>;

// ---- Everything ----

struct Tolerances {
  double primal = 1e-6;
  double dual = 1e-6;
  double complementarity = 1e-6;
  // Caps on the last two without the division by s. A looser tolerance wins.
  // With 1.0 for dual_cap, as in IPOPT, large multipliers can hide that the
  // objective is still 0.35% too high.
  double dual_cap = 1e-3;
  double complementarity_cap = 1e-4;
  // If progress stalls, kAcceptable needs all of the above times this.
  double acceptable_factor = 100.0;
  bool operator==(const Tolerances&) const = default;
};

struct SolverConfig {
  Curvature curvature;
  Mechanism mechanism;
  Acceptance acceptance;
  Relaxation relaxation;
  StepApplication step;
  Subproblem subproblem;
  Handling equalities;
  Handling dynamics;  // Dynamics rows of an OCP layout.
  Handling inequalities;
  Convexification convexification;
  Scaling scaling;
  Tolerances tolerances;
  int max_iterations = 200;
  double max_seconds = kInfinity;
  // How many threads evaluate the stages of an OcpProblem or the blocks of an
  // NlpBuilder, and work on the points of kSchur. Above 1, terms and cost
  // functions are called from several threads at once. Everything else runs on
  // the calling thread. Results are the same for every number, bit by bit.
  int threads = 1;
  // Whether Riccati fills SolveResult::gains. Off, most solves save a last
  // factorization. Solver::Feedback then returns the planned control.
  bool feedback_gains = true;

  bool operator==(const SolverConfig&) const = default;
};

// Whether equal bounds on a later state are penalized like other constraints,
// instead of holding in every step. A rollout computes each state from the
// dynamics, so holding one fixed would leave a gap before it, which exact
// dynamics require every step to close in full.
inline bool PenalizesFixedStates(const SolverConfig& config) {
  return std::holds_alternative<NonlinearRollout>(config.step) &&
         IsAugmentedLagrangian(config.equalities) &&
         IsAugmentedLagrangian(config.inequalities);
}

inline bool UsesBoxControls(const SolverConfig& config) {
  const auto* rollout = std::get_if<NonlinearRollout>(&config.step);
  return rollout != nullptr && rollout->box_controls;
}

// Lines of "field.setting: value". Round trips exactly.
std::string ToText(const SolverConfig& config);
absl::StatusOr<SolverConfig> ConfigFromText(const std::string& text);

}  // namespace slop
