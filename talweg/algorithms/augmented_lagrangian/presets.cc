#include "talweg/solver/presets.h"

namespace talweg::presets {

SolverConfig LevenbergMarquardt() {
  SolverConfig config;
  config.curvature = GaussNewton{};
  config.mechanism = talweg::LevenbergMarquardt{};
  config.acceptance = MeritFunction{};
  config.convexification = NoConvexification{};
  config.equalities = AugmentedLagrangian{};
  config.inequalities = AugmentedLagrangian{};
  return config;
}

// Constraints bend even where the cost is a sum of squares, so this uses their
// curvature. While multipliers are far off it often makes the matrix
// indefinite, and then Gauss-Newton is a better guide than a shift.
SolverConfig ProximalAl() {
  SolverConfig config;
  config.curvature = ExactHessian{.fall_back = HessianFallback::kGaussNewton};
  config.mechanism = LineSearch{};
  config.acceptance = MeritFunction{};
  config.equalities = AugmentedLagrangian{};
  config.dynamics = AugmentedLagrangian{};
  config.inequalities = AugmentedLagrangian{};
  return config;
}

}  // namespace talweg::presets
