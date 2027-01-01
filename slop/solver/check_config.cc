#include "slop/solver/check_config.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "absl/strings/str_cat.h"
#include "slop/algorithms/sqp/sqp.h"
#include "slop/linalg/elimination_plan.h"

namespace slop {
namespace {

// What an Evaluator calls the rows that an OCP layout adds.
const std::vector<std::string> kReservedGroups = {"dynamics", "initial state"};

void AddRow(double lower, double upper, const std::optional<Penalty>& soft,
            ProblemTraits* traits) {
  if (!std::isfinite(lower) && !std::isfinite(upper)) return;
  traits->has_constraints = true;
  (lower == upper ? traits->has_equalities : traits->has_inequalities) = true;
  traits->has_soft_l2 |=
      soft.has_value() && std::holds_alternative<L2Penalty>(*soft);
}

// Equal bounds fix a variable, which takes no method at all, except for later
// states in a rollout: see PenalizesFixedStates. Either vector may be empty.
void AddBounds(const Eigen::VectorXd& lower, const Eigen::VectorXd& upper,
               ProblemTraits* traits) {
  for (Index j = 0; j < std::max(lower.size(), upper.size()); ++j) {
    const double l = lower.size() > 0 ? lower[j] : -kInfinity;
    const double u = upper.size() > 0 ? upper[j] : kInfinity;
    if (l == u || (std::isinf(l) && std::isinf(u))) continue;
    traits->has_constraints = true;
    traits->has_inequalities = true;
  }
}

}  // namespace

ProblemTraits GetTraits(const Nlp& problem) {
  const NlpStructure& s = problem.structure();
  ProblemTraits traits;
  traits.layout = s.layout;
  // An OCP layout reserves some rows for the initial state and dynamics.
  std::vector<unsigned char> reserved;
  if (const auto* layout = std::get_if<OcpLayout>(&s.layout)) {
    const OcpOffsets ocp(*layout);
    reserved.assign(ocp.num_rows, 0);
    std::fill_n(reserved.begin(), ocp.num_initial_rows, 1);
    for (const StageOffsets& stage : ocp.stages) {
      std::fill_n(reserved.begin() + stage.dynamics, stage.num_dynamics, 1);
    }
  }
  traits.num_steps =
      s.manifold == nullptr ? s.num_variables : s.manifold->tangent_size();
  if (traits.has_ocp_layout()) traits.groups = kReservedGroups;
  size_t row = 0;
  for (const ConstraintGroup& group : s.constraints) {
    traits.groups.push_back(group.name);
    for (Index i = 0; i < group.lower.size(); ++i, ++row) {
      if (row < reserved.size() && reserved[row]) continue;
      AddRow(group.lower[i], group.upper[i], group.soft, &traits);
    }
  }
  AddBounds(s.x_lower, s.x_upper, &traits);
  traits.has_residuals = !s.residuals.empty();
  if (!s.hessian.has_value()) {
    traits.missing_objective_hessian = 0;
    if (traits.has_ocp_layout()) traits.missing_dynamics_hessian = 0;
    if (!s.constraints.empty()) traits.missing_constraint_hessian = 0;
  }
  return traits;
}

ProblemTraits GetTraits(const OcpProblem& problem) {
  ProblemTraits traits;
  const auto layout = problem.layout();
  traits.layout = layout;
  traits.is_ocp_problem = true;
  traits.box_compatible =
      problem.num_parameters() == 0 && !layout.stages.empty() &&
      layout.num_initial_rows == layout.stages.front().num_states;
  traits.num_steps = OcpOffsets(layout).num_steps;
  traits.groups = kReservedGroups;
  const auto mark = [](Index k, bool missing, Index* first) {
    if (missing && *first < 0) *first = k;
  };
  for (Index k = 0; k < problem.num_stages(); ++k) {
    const StageStructure& s = problem.stage(k).structure();
    traits.fixes_later_states |= k > 0 && s.x_lower.size() > 0 &&
                                 s.x_upper.size() > 0 &&
                                 (s.x_lower.array() == s.x_upper.array()).any();
    // The box sweep does not know fixed states. There are none: a given first
    // state ignores its bounds, and on later states equal bounds are part of
    // the augmented Lagrangian.
    traits.box_compatible &= s.state->is_euclidean();
    for (const ConstraintGroup& group : s.constraints) {
      traits.groups.push_back(group.name);
      for (Index i = 0; i < group.lower.size(); ++i) {
        AddRow(group.lower[i], group.upper[i], group.soft, &traits);
      }
    }
    AddBounds(s.x_lower, s.x_upper, &traits);
    AddBounds(s.u_lower, s.u_upper, &traits);
    traits.has_residuals |= !s.residuals.empty();
    mark(k, !s.cost_hessian.has_value(), &traits.missing_objective_hessian);
    mark(k, s.next_state != nullptr && !s.dynamics_hessian.has_value(),
         &traits.missing_dynamics_hessian);
    mark(k, !s.constraints.empty() && !s.constraint_hessian.has_value(),
         &traits.missing_constraint_hessian);
  }
  const Index num_parameters = problem.num_parameters();
  AddBounds(problem.parameter_bounds().lower.Expand(num_parameters),
            problem.parameter_bounds().upper.Expand(num_parameters), &traits);
  return traits;
}

SolverConfig ResolveAuto(const ProblemTraits& traits, SolverConfig config) {
  // Up to about this size, a dense solver is also faster on sparse matrices.
  constexpr Index kMaxDenseSteps = 50;
  // Points outnumber cameras by far. In a pose graph, up to half of the poses
  // can be eliminated, with little gain.
  constexpr double kSchurShare = 0.6;
  const bool dense = std::holds_alternative<DenseLayout>(traits.layout);
  if (std::holds_alternative<Auto>(config.subproblem)) {
    if (traits.has_ocp_layout()) {
      config.subproblem = Riccati{};
    } else if (const auto* sparse = std::get_if<SparseLayout>(&traits.layout);
               sparse != nullptr && traits.num_steps > kMaxDenseSteps &&
               std::holds_alternative<LevenbergMarquardt>(config.mechanism) &&
               std::holds_alternative<GaussNewton>(config.curvature) &&
               EliminableShare(*sparse, traits.num_steps) > kSchurShare) {
      config.subproblem = Cholesky{.backend = CholeskyBackend::kSchur};
    } else {
      config.subproblem = Ldl{};
    }
  }
  if (auto* ldl = std::get_if<Ldl>(&config.subproblem);
      ldl != nullptr && ldl->backend == LdlBackend::kAuto) {
    ldl->backend = dense || traits.num_steps <= kMaxDenseSteps
                       ? LdlBackend::kDense
                       : LdlBackend::kMumps;
  }
  if (auto* cholesky = std::get_if<Cholesky>(&config.subproblem);
      cholesky != nullptr && cholesky->backend == CholeskyBackend::kAuto) {
    cholesky->backend =
        dense ? CholeskyBackend::kDense : CholeskyBackend::kSparse;
  }
  if (auto* qp = std::get_if<QpSolver>(&config.subproblem);
      qp != nullptr && qp->backend == QpBackendType::kAuto) {
    qp->backend = UsesDenseQp(traits.layout, traits.num_steps)
                      ? QpBackendType::kDaqp
                  : traits.has_ocp_layout() ? QpBackendType::kInterior
                                            : QpBackendType::kPiqp;
  }
  return config;
}

std::vector<ConfigIssue> CheckConfig(const ProblemTraits& traits,
                                     const SolverConfig& config) {
  std::vector<ConfigIssue> issues;
  const SolverConfig resolved = ResolveAuto(traits, config);
  const ConfigCheck check{traits, resolved, issues};
  CheckGeneralRules(check);
  CheckAugmentedLagrangianRules(check);
  CheckSqpRules(check);
  return issues;
}

std::vector<ConfigIssue> CheckConfig(const Nlp& problem,
                                     const SolverConfig& config) {
  return CheckConfig(GetTraits(problem), config);
}

std::vector<ConfigIssue> CheckConfig(const OcpProblem& problem,
                                     const SolverConfig& config) {
  return CheckConfig(GetTraits(problem), config);
}

absl::Status ToStatus(const std::vector<ConfigIssue>& issues) {
  if (issues.empty()) return absl::OkStatus();
  std::string message = "The config does not work for this problem:";
  for (const ConfigIssue& issue : issues) {
    absl::StrAppend(&message, "\n", issue.field, ": ", issue.message);
  }
  return absl::InvalidArgumentError(message);
}

}  // namespace slop
