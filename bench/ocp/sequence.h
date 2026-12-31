// Solves a sequence of problems, member by member in one process: a recorded
// one such as mpc_arm6, as a controller would, or one whose bounds tighten,
// such as push_box_relaxed.
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "bench/common/solution_file.h"
#include "bench/nlp/solver_args.h"
#include "bench/ocp/flat_ocp.h"

namespace bench {

// Problem ids without an instance, such as "mpc_arm6" but not "pendulum".
bool IsSequence(const SolverArgs& args);

// Every member, in order. The options `first` and `count` pick a part.
std::vector<std::shared_ptr<const CompiledOcp>> LoadSequence(
    const SolverArgs& args);

// The value of an option, or `otherwise`.
std::string Option(const SolverArgs& args, const std::string& name,
                   const std::string& otherwise);

// Whether an option belongs to this file, and not to the solver.
bool IsSequenceOption(const std::string& name);

// With the option perturb=<seed>, moves the first guess of a problem, but not
// its fixed initial state, by up to perturb_size * (1 + |value|), by default
// 1e-10. The same for every solver.
void PerturbFlat(const SolverArgs& args, FlatOcp* problem);

// A solution of member i as a guess for member i + 1: every stage moves one
// step earlier, the last running stage is repeated and the final one stays, as
// in talweg::Trajectory::ShiftHorizon. Multipliers whose number changes are
// zero.
SolutionFile ShiftFlat(const FlatOcp& from, const FlatOcp& to,
                       const SolutionFile& solution);

// Calls solve(problem, start) for every member and writes its result to
// `<solution path>.<member>`. `start` is the shifted answer to the last member,
// or null at first, after a failure, and always with the option warm=0. With
// shift=0 it is not shifted. With one_iteration=1 every answer is passed on:
// the solver has to stop after one iteration if it gets a start.
int RunSequence(
    const SolverArgs& args,
    const std::function<SolutionFile(FlatOcp&, const SolutionFile*)>& solve);

}  // namespace bench
