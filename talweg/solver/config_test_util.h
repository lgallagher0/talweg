// Combinations that are no presets but have to keep working.

#pragma once

#include "talweg/solver/config.h"

namespace talweg {

// An interior point method whose equations are penalized, as in SIP.
inline SolverConfig PenalizedInteriorPoint() {
  SolverConfig config;
  config.mechanism = LineSearch{.max_corrections = 0};
  config.acceptance = MeritFunction{};
  // With the usual 10, iterates of some tuning problems settle at infeasible
  // points before the penalty has grown.
  config.equalities = AugmentedLagrangian{.initial_penalty = 100.0};
  config.dynamics = AugmentedLagrangian{.initial_penalty = 100.0};
  config.inequalities = Barrier{};
  return config;
}

}  // namespace talweg
