#include "talweg/solver/presets.h"

namespace talweg::presets {

SolverConfig InteriorPoint() {
  SolverConfig config;
  config.curvature = ExactHessian{};
  config.mechanism = LineSearch{};
  config.acceptance = Filter{};
  config.relaxation = Restoration{};
  config.inequalities = Barrier{};
  config.scaling = GradientScaling{};
  return config;
}

}  // namespace talweg::presets
