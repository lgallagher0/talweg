#include "talweg/solver/presets.h"

namespace talweg::presets {

SolverConfig Newton() {
  SolverConfig config;
  config.curvature = ExactHessian{};
  return config;
}

}  // namespace talweg::presets
