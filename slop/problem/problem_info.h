#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "slop/core/layout.h"
#include "slop/core/types.h"
#include "slop/problem/loss.h"

namespace slop {

enum class RowRole : unsigned char { kConstraint, kDynamics, kInitialState };

enum class RowType : unsigned char {
  kEquality,
  kInequality,
  // No finite bound, or depends only on fixed variables. Algorithms leave it
  // out. The convergence test still measures its violation.
  kFree,
};

// Rows that share a penalty parameter and a scale. In a control problem, groups
// with the same name in different stages are one group, all dynamics rows are
// another, called "dynamics", and all initial rows a third, "initial state".
struct RowGroup {
  std::string name;
  RowRole role = RowRole::kConstraint;
  std::optional<Penalty> soft;
};

// Where a stage's variables are in the vector of points.
struct StagePoints {
  Index x = 0;
  Index nx = 0;  // Point size.
  Index u = 0;
  Index nu = 0;
};

// The problem as every algorithm sees it: a general NLP over vectors, whatever
// class the user wrote. Built by the Evaluator.
//
//   minimize   f(x)                             residuals included
//   subject to row_lower <= c(x) <= row_upper   dynamics and initial included
//              lower     <=   x  <= upper       on flat coordinates only
//
// `x` holds points. Steps, derivatives and variable bounds are indexed by step
// coordinate. Row order is that of the layout.
//
// Sizes, types and which bounds are finite never change. The values of finite
// bounds may change between solves, but equal ones stay equal.
struct ProblemInfo {
  MatrixLayout layout;
  std::shared_ptr<const OcpOffsets> ocp;  // Null unless it is an OcpLayout.
  std::vector<StagePoints> stage_points;  // OCP only.

  Index num_points = 0;  // Size of x.
  Index num_steps = 0;   // n: size of dx.
  Index num_rows = 0;    // m

  // Simple bounds, by step coordinate. Infinite where there is none.
  Eigen::VectorXd lower;
  Eigen::VectorXd upper;
  // The entry of x that a bounded step coordinate moves, one for one. -1 if the
  // coordinate is not flat, and then it has no bounds.
  std::vector<Index> point_of_step;
  // Equal bounds. The variable stays in every vector and matrix, and the linear
  // solver pins its step. See KktSystem::pinned.
  std::vector<unsigned char> fixed;
  // By step coordinate, whether an initial row holds it. Where the row is
  // satisfied, that fixes the coordinate like equal bounds do.
  std::vector<unsigned char> initial;

  // Rows, after scaling.
  Eigen::VectorXd row_lower;
  Eigen::VectorXd row_upper;
  std::vector<RowType> row_type;
  std::vector<Index> row_group;
  std::vector<RowGroup> groups;

  // Algorithms see objective_scale * f and row_scale[i] * c_i. Multipliers of
  // the original problem are row_scale[i] * lambda[i] / objective_scale and
  // z / objective_scale.
  double objective_scale = 1.0;
  Eigen::VectorXd row_scale;

  // Typical sizes of steps, from UserScaling, or all 1. They do not change the
  // problem. The trust region is |dx_j| <= radius * step_size[j], and a Hessian
  // shift adds shift / step_size[j]^2.
  Eigen::VectorXd step_size;

  bool has_lower(Index j) const { return lower[j] > -kInfinity; }
  bool has_upper(Index j) const { return upper[j] < kInfinity; }
  bool row_has_lower(Index i) const { return row_lower[i] > -kInfinity; }
  bool row_has_upper(Index i) const { return row_upper[i] < kInfinity; }
  RowRole role(Index i) const { return groups[row_group[i]].role; }
  const std::optional<Penalty>& soft(Index i) const {
    return groups[row_group[i]].soft;
  }
};

// For messages, such as "stage 4, u[0]" and "stage 4, constraint hand, row 1".
std::string VariableName(const ProblemInfo& info, Index step_coordinate);
std::string RowName(const ProblemInfo& info, Index row);

// Whether two problems differ only in what may change between solves.
bool HaveSameStructure(const ProblemInfo& a, const ProblemInfo& b);

}  // namespace slop
