#include <variant>

#include "talweg/solver/check_config.h"

namespace talweg {
namespace {

void CheckHandling(const ConfigCheck& check, const char* field,
                   const Handling& handling) {
  // Conditions are written so that NaN fails them.
  if (const auto* a = std::get_if<AugmentedLagrangian>(&handling)) {
    if (!(a->initial_penalty >= 0.0 && a->max_penalty > 0.0 &&
          a->max_penalty >= a->initial_penalty && a->growth > 1.0)) {
      check.Invalid(field,
                    "AugmentedLagrangian needs initial_penalty >= 0, "
                    "max_penalty > 0 and >= initial_penalty, and growth > 1");
    }
    if (!(a->required_reduction > 0.0 && a->required_reduction < 1.0)) {
      check.Invalid(field,
                    "AugmentedLagrangian.required_reduction must be between 0 "
                    "and 1");
    }
  }
}

}  // namespace

void CheckAugmentedLagrangianRules(const ConfigCheck& check) {
  const SolverConfig& config = check.config;
  CheckHandling(check, "equalities", config.equalities);
  CheckHandling(check, "dynamics", config.dynamics);
  CheckHandling(check, "inequalities", config.inequalities);
  if (const auto* lm = std::get_if<LevenbergMarquardt>(&config.mechanism)) {
    if (!(lm->min_damping > 0.0 && lm->initial_damping >= lm->min_damping &&
          lm->max_damping >= lm->initial_damping &&
          lm->max_damping < kInfinity)) {
      check.Invalid("mechanism",
                    "LevenbergMarquardt needs 0 < min_damping <= "
                    "initial_damping <= max_damping < infinity");
    }
    if (!(lm->floor > 0.0)) {
      check.Invalid("mechanism", "LevenbergMarquardt.floor must be positive");
    }
    if (!(lm->min_gain_ratio > 0.0 && lm->min_gain_ratio < 1.0)) {
      check.Invalid("mechanism",
                    "LevenbergMarquardt.min_gain_ratio must be between 0 and "
                    "1");
    }
  }
}

}  // namespace talweg
