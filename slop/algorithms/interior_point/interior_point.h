// What the interior-point family plugs into the solver.

#pragma once

#include <memory>
#include <vector>

#include "slop/problem/problem_info.h"
#include "slop/solver/config.h"
#include "slop/solver/constraint_handler.h"
#include "slop/solver/strategies.h"

namespace slop {

// A barrier on every variable bound that is not fixed, on the slacks of rows
// with `barrier`, and on the elastics of rows with `elastic`. Copies what it
// needs from `treatments`. `info` must outlive it.
std::unique_ptr<ConstraintHandler> MakeBarrierHandler(
    const Barrier& options, const Tolerances& tolerances,
    const ProblemInfo& info, const std::vector<RowTreatment>& treatments);

// Restoration for the barrier: a nested loop with its own Formulation, whose
// hard rows are elastic and whose soft rows are free. Initial rows never are,
// and dynamics only in a second attempt, if the first one fails.
std::unique_ptr<RelaxationMethod> MakeBarrierRestoration(
    const Restoration& options, const SolverConfig& config);

}  // namespace slop
