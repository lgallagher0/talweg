#include "slop/solver/presets.h"

namespace slop::presets {

SolverConfig Newton() {
  SolverConfig config;
  config.curvature = ExactHessian{};
  return config;
}

}  // namespace slop::presets
