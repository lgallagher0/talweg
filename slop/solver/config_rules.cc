// Combinations of settings that cannot work or are not supported, and limits on
// single settings.

#include <string>
#include <variant>

#include "absl/algorithm/container.h"
#include "absl/strings/str_cat.h"
#include "slop/solver/check_config.h"

namespace slop {
namespace {

template <typename T, typename Variant>
bool Is(const Variant& choice) {
  return std::holds_alternative<T>(choice);
}

// Combinations that cannot work.
void CheckInvalid(const ConfigCheck& check) {
  const SolverConfig& config = check.config;
  const ProblemTraits& problem = check.problem;
  const bool ocp = problem.has_ocp_layout();
  const bool qp_or_lp = IsQpOrLp(config.subproblem);
  const bool exact_inequalities =
      problem.has_inequalities && Is<Exact>(config.inequalities);

  if (Is<NonlinearRollout>(config.step)) {
    if (!problem.is_ocp_problem) {
      check.Invalid("step", "NonlinearRollout needs an OcpProblem");
    }
    if (!Is<Riccati>(config.subproblem)) {
      check.Invalid("step",
                    "NonlinearRollout needs feedback gains, which only Riccati "
                    "provides");
    }
  }
  if (Is<Riccati>(config.subproblem) && !ocp) {
    check.Invalid("subproblem", "Riccati needs an OcpProblem or an OCP layout");
  }
  if (exact_inequalities && !qp_or_lp) {
    check.Invalid("inequalities",
                  "Exact inequalities need a QP or LP solver as the "
                  "subproblem. Otherwise use a Barrier or an "
                  "AugmentedLagrangian");
  }
  if (Is<Barrier>(config.equalities)) {
    check.Invalid("equalities",
                  "A Barrier works for inequalities only, since an equality "
                  "has no interior");
  }
  if (Is<Barrier>(config.dynamics)) {
    check.Invalid("dynamics",
                  "A Barrier works for inequalities only, since an equality "
                  "has no interior");
  }
  if (const auto* cholesky = std::get_if<Cholesky>(&config.subproblem);
      cholesky != nullptr && cholesky->backend == CholeskyBackend::kSchur &&
      !std::holds_alternative<SparseLayout>(problem.layout)) {
    check.Invalid("subproblem",
                  "The Schur complement finds its blocks in the sparsity "
                  "pattern, so it needs a sparse layout");
  }
  // The Schur complement solver hands exact rows to an LDL solver.
  if (const auto* cholesky = std::get_if<Cholesky>(&config.subproblem);
      cholesky != nullptr && cholesky->backend != CholeskyBackend::kSchur) {
    if (problem.has_equalities && Is<Exact>(config.equalities)) {
      check.Invalid("subproblem",
                    "Cholesky cannot handle Exact equalities. Use Ldl, or an "
                    "AugmentedLagrangian");
    }
    if (ocp) {
      check.Invalid("subproblem",
                    "Cholesky cannot handle the initial state and dynamics of "
                    "an OCP layout, which are exact. Use Riccati or Ldl");
    }
  }
  const auto* lp = std::get_if<LpSolver>(&config.subproblem);
  if ((lp != nullptr || Is<ZeroCurvature>(config.curvature)) &&
      !Is<TrustRegion>(config.mechanism)) {
    check.Invalid("mechanism",
                  "An LpSolver or ZeroCurvature needs a TrustRegion, since no "
                  "curvature limits the step");
  }
  if (lp != nullptr && !lp->equality_step &&
      !Is<ZeroCurvature>(config.curvature)) {
    check.Invalid("curvature",
                  "An LpSolver without equality_step needs ZeroCurvature");
  }
  if (Is<LBfgs>(config.curvature) && Is<Riccati>(config.subproblem)) {
    check.Invalid("curvature",
                  "LBfgs mixes stages, so it does not work with Riccati. Use "
                  "QuasiNewton, or Ldl as the subproblem");
  }
  if (Is<QuasiNewton>(config.curvature) &&
      std::holds_alternative<SparseLayout>(problem.layout)) {
    check.Invalid("curvature",
                  "QuasiNewton fills the matrix, so it needs a dense or OCP "
                  "layout. Use LBfgs");
  }
  if (!Is<MeritFunction>(config.acceptance) &&
      (problem.has_constraints || ocp) && Is<NoRelaxation>(config.relaxation)) {
    check.Invalid("relaxation",
                  "A Filter or Funnel can reject every step, so it needs "
                  "Restoration or Elastic");
  }
  if (const auto* exact = std::get_if<ExactHessian>(&config.curvature)) {
    if (!problem.is_ocp_problem && !problem.has_residuals &&
        problem.missing_objective_hessian >= 0) {
      check.Invalid("curvature",
                    "ExactHessian needs second derivatives, which the problem "
                    "does not supply");
    }
    const auto missing = [&](const char* part, Index stage) {
      check.Invalid(
          "curvature",
          problem.is_ocp_problem
              ? absl::StrCat("ExactHessian.", part, " is on, but stage ", stage,
                             " does not supply it")
              : absl::StrCat("ExactHessian.", part,
                             " is on, but the problem does not supply it"));
    };
    if (exact->dynamics && problem.missing_dynamics_hessian >= 0) {
      missing("dynamics", problem.missing_dynamics_hessian);
    }
    if (exact->constraints && problem.missing_constraint_hessian >= 0) {
      missing("constraints", problem.missing_constraint_hessian);
    }
  }
}

// Combinations that could work, but are not implemented.
void CheckNotSupported(const ConfigCheck& check) {
  const SolverConfig& config = check.config;
  const ProblemTraits& problem = check.problem;
  const bool qp_or_lp = IsQpOrLp(config.subproblem);

  if (Is<NonlinearRollout>(config.step)) {
    if (UsesBoxControls(config)) {
      const auto* search = std::get_if<LineSearch>(&config.mechanism);
      if (!problem.box_compatible ||
          !IsAugmentedLagrangian(config.equalities) ||
          !IsAugmentedLagrangian(config.inequalities) || search == nullptr ||
          search->max_corrections != 0 ||
          !Is<NoRelaxation>(config.relaxation)) {
        check.NotSupported(
            "step.box_controls",
            "Box controls need Euclidean states, a given initial state without "
            "equal bounds, no parameters, AL for other constraints, and a line "
            "search without corrections or relaxation");
      }
    }
    if (!Is<Exact>(config.dynamics)) {
      check.NotSupported("dynamics", "NonlinearRollout needs Exact dynamics");
    }
    if (!Is<MeritFunction>(config.acceptance)) {
      check.NotSupported("acceptance",
                         "NonlinearRollout needs a MeritFunction");
    }
    if (Is<TrustRegion>(config.mechanism)) {
      check.NotSupported("mechanism",
                         "NonlinearRollout needs a LineSearch or "
                         "LevenbergMarquardt");
    }
  }
  // For a MeritFunction only. The rule for Filter and Funnel is below.
  if (Is<Restoration>(config.relaxation) &&
      Is<MeritFunction>(config.acceptance) && !qp_or_lp &&
      ((problem.has_inequalities &&
        IsAugmentedLagrangian(config.inequalities)) ||
       (problem.fixes_later_states && PenalizesFixedStates(config)))) {
    check.NotSupported("relaxation",
                       "Restoration does not work with penalized inequalities "
                       "or bounds");
  }
  if (Is<Elastic>(config.relaxation) && !qp_or_lp) {
    check.NotSupported("relaxation", "Elastic needs a QP or LP solver");
  }
  if (Is<TrustRegion>(config.mechanism) && !qp_or_lp) {
    check.NotSupported("mechanism", "TrustRegion needs a QP or LP solver");
  }
  if (qp_or_lp && !Is<Exact>(config.inequalities)) {
    check.NotSupported("inequalities",
                       "A QP or LP solver needs Exact inequalities");
  }
  if (Is<LevenbergMarquardt>(config.mechanism)) {
    if (!Is<GaussNewton>(config.curvature) &&
        !Is<ExactHessian>(config.curvature)) {
      check.NotSupported("curvature",
                         "LevenbergMarquardt needs GaussNewton or an "
                         "ExactHessian");
    }
    if (qp_or_lp) {
      check.NotSupported("subproblem",
                         "LevenbergMarquardt does not work with a QP or LP "
                         "solver");
    }
  }
  if (!Is<MeritFunction>(config.acceptance)) {
    const char* message =
        "A Filter or Funnel does not work with penalty methods. Use a "
        "MeritFunction";
    if (problem.has_equalities && IsAugmentedLagrangian(config.equalities)) {
      check.NotSupported("equalities", message);
    }
    if (problem.has_ocp_layout() && IsAugmentedLagrangian(config.dynamics)) {
      check.NotSupported("dynamics", message);
    }
    if (problem.has_inequalities &&
        IsAugmentedLagrangian(config.inequalities)) {
      check.NotSupported("inequalities", message);
    }
  }
}

void CheckValues(const ConfigCheck& check) {
  const SolverConfig& config = check.config;
  // Conditions are written so that NaN fails them.
  const auto require = [&check](bool ok, const char* field,
                                const char* message) {
    if (!ok) check.Invalid(field, message);
  };
  const Tolerances& t = config.tolerances;
  require(t.primal > 0.0 && t.dual > 0.0 && t.complementarity > 0.0 &&
              t.dual_cap > 0.0 && t.complementarity_cap > 0.0,
          "tolerances", "Tolerances and caps must be positive");
  require(t.acceptable_factor >= 1.0, "tolerances",
          "acceptable_factor must be at least 1");
  require(config.max_iterations >= 0, "max_iterations",
          "max_iterations must not be negative");
  require(config.max_seconds >= 0.0, "max_seconds",
          "max_seconds must not be negative");
  require(config.threads >= 1, "threads", "threads must be at least 1");

  if (const auto* s = std::get_if<LineSearch>(&config.mechanism)) {
    require(s->shrink > 0.0 && s->shrink < 1.0, "mechanism",
            "LineSearch.shrink must be between 0 and 1");
  }
  if (const auto* m = std::get_if<MeritFunction>(&config.acceptance)) {
    require(m->armijo > 0.0 && m->armijo < 0.5, "acceptance",
            "MeritFunction.armijo must be between 0 and 0.5");
    require(m->max_infeasibility >= 1.0, "acceptance",
            "MeritFunction.max_infeasibility must be at least 1");
  }
  if (const auto* s = std::get_if<Shift>(&config.convexification)) {
    require(s->initial > 0.0 && s->min > 0.0 && s->max >= s->initial,
            "convexification",
            "Shift needs initial > 0, min > 0 and max >= initial");
    require(s->growth > 1.0 && s->shrink >= 1.0, "convexification",
            "Shift needs growth > 1 and shrink >= 1");
  }
  if (const auto* s = std::get_if<GradientScaling>(&config.scaling)) {
    require(s->max_gradient > 0.0, "scaling",
            "GradientScaling.max_gradient must be positive");
  }
  if (const auto* s = std::get_if<UserScaling>(&config.scaling)) {
    bool positive = s->objective > 0.0 && s->objective < kInfinity;
    for (const auto& [name, size] : s->constraints) {
      positive = positive && size > 0.0 && size < kInfinity;
      if (!absl::c_linear_search(check.problem.groups, name)) {
        check.Invalid("scaling",
                      absl::StrCat("There is no constraint called ", name));
      }
    }
    for (const double size : s->variables) {
      positive = positive && size > 0.0 && size < kInfinity;
    }
    require(positive, "scaling",
            "Typical sizes in UserScaling must be positive and finite");
    const Index given = static_cast<Index>(s->variables.size());
    if (given != 0 && given != check.problem.num_steps) {
      check.Invalid("scaling", absl::StrCat("UserScaling.variables has ", given,
                                            " entries, but steps have size ",
                                            check.problem.num_steps));
    }
  }
}

}  // namespace

void CheckGeneralRules(const ConfigCheck& check) {
  CheckInvalid(check);
  CheckNotSupported(check);
  CheckValues(check);
}

}  // namespace slop
