#pragma once

#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "talweg/core/layout.h"
#include "talweg/problem/nlp.h"
#include "talweg/problem/ocp_problem.h"
#include "talweg/solver/config.h"

namespace talweg {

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
  bool is_ocp_problem = false;    // An OcpProblem, not only an OCP layout.
  bool has_constraints = false;   // Rows or bounds, but not dynamics.
  bool has_equalities = false;    // Neither dynamics nor initial rows.
  bool has_inequalities = false;  // Including bounds that are not equal.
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

// What Barrier::subproblem_tolerance = 0 stands for. The first is for control
// problems with Exact dynamics. Their solves that start warm, and all other
// problems, take the second.
inline constexpr double kColdControlTolerance = 100.0;
inline constexpr double kSubproblemTolerance = 10.0;

// Replaces Auto, and kAuto backends, by what the layout calls for. Assumes cold
// starts.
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

}  // namespace talweg
