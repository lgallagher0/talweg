#pragma once

#include "Eigen/Core"
#include "absl/status/statusor.h"
#include "bench/nlp/solver_args.h"
#include "slop/solver/config.h"
#include "slop/solver/results.h"

namespace bench {

// Builds a config from a runner's options:
//
//   preset=<name>     A function of slop::presets, e.g. InteriorPoint (the
//                     default) or FilterSqp.
//   field=Option      Makes another choice, with that option's defaults.
//   field.setting=v   Changes one line of the config's text form. Must come
//                     after the choice it belongs to.
//
// Ignores the options that the programs read themselves: layout, trace,
// iterates, manifold, perturb, perturb_size, warm, first, count, shift and
// one_iteration.
absl::StatusOr<slop::SolverConfig> MakeSlopConfig(const SolverArgs& args);

// With the option perturb=<seed>, moves every entry of the start by up to
// perturb_size * (1 + |value|), by default 1e-10. Seed 0, the default, changes
// nothing.
void PerturbStart(const SolverArgs& args, Eigen::VectorXd* start);

// The harness's name for a status.
const char* SlopClaim(slop::SolveStatus status);

}  // namespace bench
