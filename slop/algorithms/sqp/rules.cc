#include <variant>

#include "slop/solver/check_config.h"

namespace slop {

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
  if (qp_or_lp && check.problem.has_soft_l2) {
    check.NotSupported("subproblem",
                       "A QP or LP solver does not support soft constraints "
                       "with an L2Penalty. Use an L1Penalty or a residual, or "
                       "a Barrier or AugmentedLagrangian with a KKT solver");
  }
}

}  // namespace slop
