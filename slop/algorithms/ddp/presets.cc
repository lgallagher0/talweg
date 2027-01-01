#include "slop/solver/presets.h"

namespace slop::presets {

// Exact Hessians include the curvature of constraints and dynamics, weighted by
// the multipliers. Without it, as in Gauss-Newton, fewer control problems are
// solved. Projection matters only for costs without residuals, where
// InteriorPoint is usually as fast or faster.
SolverConfig Ddp() {
  SolverConfig config;
  config.curvature = ExactHessian{.fall_back = HessianFallback::kProjection};
  config.mechanism = LineSearch{.max_corrections = 0};
  config.acceptance = MeritFunction{};
  config.step = NonlinearRollout{};
  config.subproblem = Riccati{};
  config.equalities = config.inequalities = AugmentedLagrangian{};
  return config;
}

}  // namespace slop::presets
