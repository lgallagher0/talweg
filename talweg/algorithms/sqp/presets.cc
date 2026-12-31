#include "talweg/solver/presets.h"

namespace talweg::presets {

SolverConfig FilterSqp() {
  SolverConfig config;
  config.curvature = ExactHessian{};
  config.mechanism = TrustRegion{};
  // As in Fletcher and Leyffer (2002). The objective decides whenever the
  // predicted decrease outweighs the square of the infeasibility.
  config.acceptance = Filter{.infeasibility_margin = 1e-3,
                             .objective_margin = 1e-3,
                             .switching_factor = 0.999,
                             .switching_infeasibility_power = 2.0,
                             .switching_objective_power = 1.0,
                             .armijo = 1e-4,
                             .max_infeasibility = 100.0,
                             .min_infeasibility = 1e10};
  config.relaxation = Restoration{};
  config.subproblem = QpSolver{};
  return config;
}

SolverConfig FunnelSqp() {
  SolverConfig config = FilterSqp();
  config.acceptance = Funnel{};
  return config;
}

SolverConfig Slp() {
  SolverConfig config = FilterSqp();
  config.curvature = ZeroCurvature{};
  config.subproblem = LpSolver{};
  config.convexification = NoConvexification{};
  return config;
}

SolverConfig Slqp() {
  SolverConfig config = FilterSqp();
  config.subproblem = LpSolver{.equality_step = true};
  return config;
}

}  // namespace talweg::presets
