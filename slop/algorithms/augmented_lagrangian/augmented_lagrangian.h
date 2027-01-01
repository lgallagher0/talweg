// What the augmented Lagrangian and least-squares family plugs into the solver.

#pragma once

#include <memory>
#include <vector>

#include "slop/problem/problem_info.h"
#include "slop/solver/config.h"
#include "slop/solver/constraint_handler.h"
#include "slop/solver/strategies.h"

namespace slop {

// Takes care of every row whose method is kAugmentedLagrangian, soft L2 rows
// included, and of variable bounds if config.inequalities is an augmented
// Lagrangian. Fixed variables, and controls that the box sweep keeps inside
// their bounds, are not its own. Settings come from the config's three Handling
// fields, by row. Needed whenever such a row or bound exists, so also for soft
// rows of an otherwise exact or barrier method. Copies what it needs from
// `treatments`. `info` must outlive it.
std::unique_ptr<ConstraintHandler> MakeAugmentedLagrangianHandler(
    const SolverConfig& config, const ProblemInfo& info,
    const std::vector<RowTreatment>& treatments);

std::unique_ptr<StepMechanism> MakeLevenbergMarquardt(
    const LevenbergMarquardt& options);

}  // namespace slop
