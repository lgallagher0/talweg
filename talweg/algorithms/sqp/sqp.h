// What the SQP family plugs into the solver.

#pragma once

#include <memory>

#include "absl/status/statusor.h"
#include "talweg/problem/evaluator.h"
#include "talweg/solver/config.h"
#include "talweg/solver/strategies.h"

namespace talweg {

// Solves a QP or LP for each step, then an equality-constrained step if
// config.subproblem asks for one. Small problems use NonconvexQp, and larger
// ones a ShiftedQp, followed by an active-set method with state.kkt_solver.
// Returns an error if the problem has soft constraints with an L2Penalty.
absl::StatusOr<std::unique_ptr<StepSolver>> MakeQpStepSolver(
    const SolverConfig& config, const Evaluator& evaluator);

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

}  // namespace talweg
