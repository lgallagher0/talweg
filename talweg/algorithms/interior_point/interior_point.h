// What the interior-point family plugs into the solver. Functions that are not
// built yet return null, and CheckInteriorPointRules rejects configs that would
// call them.

#pragma once

#include <memory>
#include <vector>

#include "talweg/problem/problem_info.h"
#include "talweg/solver/config.h"
#include "talweg/solver/constraint_handler.h"
#include "talweg/solver/strategies.h"

namespace talweg {

// A barrier on every variable bound that is not fixed, on the slacks of rows
// with `barrier`, and on the elastics of rows with `elastic`. Copies what it
// needs from `treatments`. `info` must outlive it.
std::unique_ptr<ConstraintHandler> MakeBarrierHandler(
    const Barrier& options, const Tolerances& tolerances,
    const ProblemInfo& info, const std::vector<RowTreatment>& treatments);

// Restoration for the barrier: a nested loop with its own Formulation, whose
// rows are elastic, except for dynamics and initial rows.
std::unique_ptr<RelaxationMethod> MakeBarrierRestoration(
    const Restoration& options, const SolverConfig& config);

}  // namespace talweg
