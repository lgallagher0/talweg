#include <variant>

#include "talweg/solver/check_config.h"

namespace talweg {

void CheckSqpRules(const ConfigCheck& check) {
  const SolverConfig& config = check.config;
  const bool qp_or_lp = IsQpOrLp(config.subproblem);
  if (qp_or_lp && check.problem.has_equalities &&
      !std::holds_alternative<Exact>(config.equalities)) {
    check.NotSupported("equalities",
                       "A QP or LP solver needs Exact equalities");
  }
  if (qp_or_lp && check.problem.has_ocp_layout() &&
      !std::holds_alternative<Exact>(config.dynamics)) {
    check.NotSupported("dynamics", "A QP or LP solver needs Exact dynamics");
  }
  const auto* qp = std::get_if<QpSolver>(&config.subproblem);
  if (qp != nullptr && qp->backend == QpBackendType::kInterior &&
      !check.problem.has_ocp_layout()) {
    check.NotSupported("subproblem",
                       "The QP solver Interior needs a problem with stages");
  }
}

}  // namespace talweg
