#pragma once

#include <memory>
#include <vector>

#include "bench/nlp/solver_args.h"
#include "bench/ocp/flat_ocp.h"
#include "talweg/problem/ocp_problem.h"
#include "talweg/problem/trajectory.h"

namespace bench {

// What talweg asked of the problem, one entry per stage so that stages can be
// evaluated in parallel.
struct StageUsage {
  std::vector<OcpEvaluationCounts> counts;
};

// An exported control problem as talweg's OcpProblem, using the same compiled
// functions as the other solvers. Fills `usage` while it is used.
//
// `manifold` turns every unit quaternion in the state into a rotation, whose
// steps have size three. Otherwise it is four ordinary numbers, as for solvers
// without manifolds, and the dynamics keep its length.
talweg::OcpProblem MakeOcpProblem(std::shared_ptr<const CompiledOcp> ocp,
                                  std::shared_ptr<StageUsage> usage = nullptr,
                                  bool manifold = false);

// Whether `b` differs from `a` only in numbers: a solver for one can take the
// other with UpdateStage.
bool HaveSameStructure(const CompiledOcp& a, const CompiledOcp& b);
// Gives `stage`, which MakeOcpProblem made for a problem with the same
// structure, the bounds of stage k of `ocp`.
void UpdateStage(const CompiledOcp& ocp, int k, talweg::Stage* stage);

// The starting point that the other solvers get.
talweg::Trajectory MakeGuess(const CompiledOcp& ocp,
                             const talweg::OcpProblem& problem);

// The same, moved by PerturbFlat.
talweg::Trajectory MakePerturbedGuess(const SolverArgs& args,
                                      std::shared_ptr<const CompiledOcp> ocp,
                                      const talweg::OcpProblem& problem);

// Converts a solution to the order of FlatOcp, with NaN for multipliers that
// are missing. Works for both kinds of problem. A rotation has three dynamics
// multipliers where FlatOcp has four, so all four are computed from the next
// stage's stationarity, which has exactly one solution.
void ToFlat(FlatOcp& flat, const talweg::OcpProblem& problem,
            const talweg::Trajectory& solution, std::vector<double>* x,
            std::vector<double>* lambda, std::vector<double>* z);

}  // namespace bench
