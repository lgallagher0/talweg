#include "talweg/solver/presets.h"

namespace talweg::presets {

// Constraints and dynamics bend, and multipliers make that count: of 65 control
// problems, Gauss-Newton solved 41 and exact Hessians 59. Projection matters
// only for costs without residuals, where InteriorPoint is usually as fast or
// faster.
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

}  // namespace talweg::presets
