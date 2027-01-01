// What a problem looks like: sizes, bounds, groups and derivative sources.
// Fixed for the life of a solver, except for bounds, whose values may change
// between solves. They may also become finite, infinite, equal or different.

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "slop/core/layout.h"
#include "slop/core/types.h"
#include "slop/problem/loss.h"
#include "slop/problem/manifold.h"

namespace slop {

enum class DerivativeSource { kAnalytic, kFiniteDifference };

// Rows with lower <= c(x) <= upper. Equal bounds make an equality.
struct ConstraintGroup {
  std::string name;
  Eigen::VectorXd lower;
  Eigen::VectorXd upper;
  std::optional<Penalty> soft;  // Empty means hard.

  // Replace the source given for the whole problem or stage, for these rows.
  // With finite differences, whatever user code writes to them is ignored.
  // `hessian` needs the problem's `hessian`, or the stage's
  // `constraint_hessian`, which it replaces.
  std::optional<DerivativeSource> jacobian = std::nullopt;
  std::optional<DerivativeSource> hessian = std::nullopt;
};

struct ResidualGroup {
  std::string name;
  Index size = 0;
  Loss loss;
  std::optional<DerivativeSource> jacobian = std::nullopt;  // As above.
  // Unlike that of a constraint, this also works if `residual_hessian` of the
  // problem or stage is empty.
  std::optional<DerivativeSource> hessian = std::nullopt;
};

struct NlpStructure {
  // Point coordinates. Without a manifold, points and steps are the same size.
  Index num_variables = 0;
  Eigen::VectorXd x_lower;  // Size num_variables, or empty for unbounded.
  Eigen::VectorXd x_upper;

  // In row order. They cover every row, including the initial and dynamics rows
  // of an OcpLayout.
  std::vector<ResidualGroup> residuals;
  std::vector<ConstraintGroup> constraints;

  DerivativeSource gradient = DerivativeSource::kAnalytic;
  DerivativeSource jacobian = DerivativeSource::kAnalytic;
  DerivativeSource residual_jacobian = DerivativeSource::kAnalytic;

  // Whether the problem can supply second derivatives. Empty means it cannot.
  // Whether they are used is up to the config.
  std::optional<DerivativeSource> hessian;
  // Replaces `hessian` for the objective. Only used if `hessian` is set.
  std::optional<DerivativeSource> objective_hessian = std::nullopt;
  // The same for the residuals, on its own. Empty means Gauss-Newton: their
  // second derivatives are left out.
  std::optional<DerivativeSource> residual_hessian = std::nullopt;

  MatrixLayout layout = DenseLayout{};
  std::shared_ptr<const Manifold> manifold;  // Null means Euclidean.
};

struct StageStructure {
  std::shared_ptr<const Manifold> state;
  std::shared_ptr<const Manifold> next_state;  // Null on the final stage.
  Index num_controls = 0;
  Index num_parameters = 0;  // Shared by all stages, e.g. final time.

  // Simple bounds. Empty means unbounded; use infinity for single entries.
  Eigen::VectorXd x_lower, x_upper;  // Size `state->point_size()`.
  Eigen::VectorXd u_lower, u_upper;  // Size `num_controls`.

  std::vector<ResidualGroup> residuals;
  std::vector<ConstraintGroup> constraints;  // Leaves out the dynamics.
  DerivativeSource cost_gradient = DerivativeSource::kAnalytic;
  DerivativeSource residual_jacobian = DerivativeSource::kAnalytic;
  DerivativeSource dynamics_jacobian = DerivativeSource::kAnalytic;
  DerivativeSource constraint_jacobian = DerivativeSource::kAnalytic;

  // Second derivatives this stage can supply. Empty means none.
  std::optional<DerivativeSource> cost_hessian;
  std::optional<DerivativeSource> dynamics_hessian;
  std::optional<DerivativeSource> constraint_hessian;
  // Empty means that residuals always use Gauss-Newton.
  std::optional<DerivativeSource> residual_hessian;
};

}  // namespace slop
