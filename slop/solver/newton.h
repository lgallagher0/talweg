// The strategies that several families of methods share, such as the KKT step,
// the line search and the merit function.

#pragma once

#include <memory>

#include "slop/problem/evaluator.h"
#include "slop/solver/config.h"
#include "slop/solver/strategies.h"

namespace slop {

// Any Curvature.
std::unique_ptr<HessianModel> MakeHessianModel(const SolverConfig& config,
                                               const Evaluator& evaluator);

// Solves the KKT system that state.formulation describes with state.kkt_solver.
// Raises the Hessian shift until the factorization is kOk, and sets
// dual_regularization when it is kSingular. Restoration makes a second one that
// shares the KKT solver.
std::unique_ptr<StepSolver> MakeKktStepSolver(const SolverConfig& config,
                                              const Evaluator& evaluator);

std::unique_ptr<StepMechanism> MakeLineSearch(const LineSearch& options);
std::unique_ptr<StepAcceptance> MakeMeritFunction(const MeritFunction& options);

// x (+) primal * dx, and every other field by its own step length.
std::unique_ptr<StepApplier> MakeLinearStep();
// Moves every field but x, by the step length of each. For every StepApplier.
void MoveAllButX(const Iterate& at, const Step& step, double primal,
                 double dual, Iterate* trial);

// Sets state.current's lambda to the values that make the gradient of the
// Lagrangian smallest, given its other multipliers. Leaves them at zero where
// that is meaningless: rows of an augmented Lagrangian or a penalty, elastic
// rows, inequalities without a barrier, and everywhere if the estimate is huge.
// Needs derivatives at the current point. Used at a start without multipliers
// and when restoration returns.
void EstimateMultipliers(SolverState& state);

}  // namespace slop
