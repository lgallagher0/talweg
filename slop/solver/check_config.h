#pragma once

#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "slop/core/layout.h"
#include "slop/problem/nlp.h"
#include "slop/problem/ocp_problem.h"
#include "slop/solver/config.h"

namespace slop {

enum class IssueKind {
  kInvalid,       // Cannot work, whatever the implementation.
  kNotSupported,  // Could work, but not in this version.
};

struct ConfigIssue {
  std::string field;    // The setting to change, such as "step".
  std::string message;  // What it needs, and what it got.
  IssueKind kind = IssueKind::kInvalid;
};

// Returns every issue. Empty means the config can run. The problem must be
// valid, as Solver::Create makes sure.
std::vector<ConfigIssue> CheckConfig(const Nlp& problem,
                                     const SolverConfig& config);
std::vector<ConfigIssue> CheckConfig(const OcpProblem& problem,
                                     const SolverConfig& config);

// One InvalidArgument error that lists every issue, or OK if there is none.
absl::Status ToStatus(const std::vector<ConfigIssue>& issues);

// ---- For the rules ----

// What rules need to know about a problem. The first stage that lacks a part is
// -1 if every stage has it, and 0 for a general Nlp that lacks it.
struct ProblemTraits {
  MatrixLayout layout;
  bool is_ocp_problem = false;  // An OcpProblem, not only an OCP layout.
  bool box_compatible = false;
  bool has_constraints = false;     // Rows or bounds, but not dynamics.
  bool has_equalities = false;      // Neither dynamics nor initial rows.
  bool has_inequalities = false;    // Including bounds that are not equal.
  bool has_soft_l2 = false;         // Any soft row with an L2Penalty.
  bool fixes_later_states = false;  // By equal bounds.
  bool has_residuals = false;
  Index num_steps = 0;
  std::vector<std::string> groups;  // Names, as in ProblemInfo::groups.
  Index missing_objective_hessian = -1;
  Index missing_dynamics_hessian = -1;
  Index missing_constraint_hessian = -1;

  bool has_ocp_layout() const {
    return std::holds_alternative<OcpLayout>(layout);
  }
};

ProblemTraits GetTraits(const Nlp& problem);
ProblemTraits GetTraits(const OcpProblem& problem);
std::vector<ConfigIssue> CheckConfig(const ProblemTraits& traits,
                                     const SolverConfig& config);

// Replaces Auto, and kAuto backends, by what the layout calls for.
SolverConfig ResolveAuto(const ProblemTraits& traits, SolverConfig config);

// Rules see the resolved config.
struct ConfigCheck {
  const ProblemTraits& problem;
  const SolverConfig& config;
  std::vector<ConfigIssue>& issues;

  void Invalid(std::string field, std::string message) const {
    issues.push_back(
        {std::move(field), std::move(message), IssueKind::kInvalid});
  }
  void NotSupported(std::string field, std::string message) const {
    issues.push_back(
        {std::move(field), std::move(message), IssueKind::kNotSupported});
  }
};

// Rules that hold for every algorithm: combinations that cannot work, limits of
// this version, and limits on single settings. In solver/config_rules.cc.
void CheckGeneralRules(const ConfigCheck& check);

// The rules of one family, in its rules.cc.
void CheckAugmentedLagrangianRules(const ConfigCheck& check);
void CheckSqpRules(const ConfigCheck& check);

}  // namespace slop
