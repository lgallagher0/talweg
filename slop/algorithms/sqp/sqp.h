// What the SQP family plugs into the solver.

#pragma once

#include <memory>

#include "absl/status/statusor.h"
#include "slop/problem/evaluator.h"
#include "slop/solver/config.h"
#include "slop/solver/strategies.h"

namespace slop {

// Solves a QP or LP for each step, then an equality-constrained step if
// config.subproblem asks for one. Small QPs use NonconvexQp. Larger ones, and
// kInterior with stages, use a ShiftedQp, followed by an active-set method with
// state.kkt_solver. Returns an error if the solver was left out of the build.
// CheckConfig has refused soft constraints with an L2Penalty.
absl::StatusOr<std::unique_ptr<StepSolver>> MakeQpStepSolver(
    const SolverConfig& config, const Evaluator& evaluator);

// Whether that takes linear systems with the matrices of the problem: for the
// equality step, and to test whether the Hessian is positive definite. With
// stages, kInterior has no other way to shift it.
bool QpNeedsKktSolver(const SolverConfig& config, const MatrixLayout& layout);

// Whether QPs of this size are solved with dense matrices.
bool UsesDenseQp(const MatrixLayout& layout, Index num_steps);

std::unique_ptr<StepMechanism> MakeTrustRegion(const TrustRegion& options);
std::unique_ptr<StepAcceptance> MakeFunnel(const Funnel& options);

// Restoration and elastic mode for exact inequalities: rows become kPenalized,
// and the QP step models them with extra variables.
std::unique_ptr<RelaxationMethod> MakeQpRestoration(const Restoration& options,
                                                    const SolverConfig& config);
std::unique_ptr<RelaxationMethod> MakeElastic(const Elastic& options,
                                              const SolverConfig& config);

}  // namespace slop
