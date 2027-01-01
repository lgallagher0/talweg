#include <variant>

#include "slop/algorithms/sqp/sqp.h"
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
  const MatrixLayout& layout = check.problem.layout;
  const auto* qp = std::get_if<QpSolver>(&config.subproblem);
  if (qp != nullptr && std::holds_alternative<LBfgs>(config.curvature) &&
      !std::holds_alternative<DenseLayout>(layout) &&
      (!UsesDenseQp(layout, check.problem.num_steps) ||
       (check.problem.has_ocp_layout() &&
        qp->backend == QpBackendType::kInterior))) {
    check.NotSupported(
        "curvature",
        "LBfgs fills the Hessian of a QP, and solvers for sparse or OCP "
        "matrices cannot use that. They are chosen above 100 step coordinates "
        "and by kInterior. Use QuasiNewton for control problems, or "
        "InteriorPoint");
  }
}

}  // namespace slop
