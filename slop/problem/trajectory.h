#pragma once

#include <memory>
#include <utility>
#include <vector>

#include "absl/types/span.h"
#include "slop/core/layout.h"
#include "slop/core/types.h"

namespace slop {

// A guess or a solution: variables, multipliers and what a warm start needs.
// Everything is in the user's units.
//
// The Lagrangian is L = f + lambda' c + z' x. A multiplier is positive when an
// upper bound is active and negative when a lower bound is. The dynamics rows
// are c = f(x_k, u_k) - x_{k+1}, and the initial rows c = x_0 - initial_state,
// where "-" is Manifold::Difference.
//
// For a general Nlp only the flat vectors are used. For a control problem, get
// one from OcpProblem::MakeTrajectory() and use the stage accessors.
class Trajectory {
 public:
  Trajectory() = default;
  explicit Trajectory(Eigen::VectorXd guess) : x(std::move(guess)) {}
  // `point_sizes` holds the point size of each stage's state, `initial_fixed`
  // the step coordinate of each initial row. With `all_free`, even new
  // coordinates introduced by a horizon shift are free.
  Trajectory(OcpLayout layout, absl::Span<const Index> point_sizes,
             std::vector<Index> initial_fixed, bool all_free = false);

  Eigen::VectorXd x;       // Points, in the order of OcpLayout.
  Eigen::VectorXd lambda;  // One per row. Empty means unknown.
  Eigen::VectorXd z;       // One per step coordinate. Empty means unknown.

  // Set by the solver and reused when warm-starting. Empty or zero: unknown.
  double barrier = 0.0;
  Eigen::VectorXd penalties;  // One per row group.

  // Moves every stage one step earlier, for the same problem one step later:
  // stage k gets what stage k + 1 had, sizes included. At the end, the last
  // running stage is repeated and the final stage stays in place, so the last
  // state appears twice. The multipliers of the first state's initial rows
  // follow from those of the dynamics that led to it and of its bounds. Does
  // nothing if the last running stage cannot follow itself, because it leads to
  // a state of another size. If running stages differ in size, this allocates
  // and clears the penalties.
  void ShiftHorizon();

  // Whether the stage accessors refer to the same entries in both. True for
  // copies, and false for the results of two calls of MakeTrajectory, even if
  // their sizes agree.
  bool SharesShape(const Trajectory& other) const {
    return shape_ == other.shape_ && x.size() == other.x.size();
  }

  // Copies everything that has the same size in `to`, stage by stage. Other
  // multipliers become zero, other variables stay as they are in `to`.
  void CopyTo(Trajectory* to) const;

  Index num_stages() const {
    return shape_ == nullptr ? 0 : static_cast<Index>(shape_->stages.size());
  }
  VectorRef state(Index k) {
    return Points(shape_->stages[k].x, shape_->stages[k].nx);
  }
  ConstVectorRef state(Index k) const {
    return Points(shape_->stages[k].x, shape_->stages[k].nx);
  }
  VectorRef control(Index k) {
    return Points(shape_->stages[k].u, shape_->stages[k].nu);
  }
  ConstVectorRef control(Index k) const {
    return Points(shape_->stages[k].u, shape_->stages[k].nu);
  }
  VectorRef parameters() { return x.tail(num_parameters()); }
  ConstVectorRef parameters() const { return x.tail(num_parameters()); }

  // Only when `lambda` and `z` are not empty.
  ConstVectorRef initial_multipliers() const {
    return lambda.head(offsets().num_initial_rows);
  }
  ConstVectorRef dynamics_multipliers(Index k) const {
    const StageOffsets& s = offsets().stages[k];
    return lambda.segment(s.dynamics, s.num_dynamics);
  }
  ConstVectorRef constraint_multipliers(Index k) const {
    const StageOffsets& s = offsets().stages[k];
    return lambda.segment(s.constraints, s.num_constraints);
  }
  ConstVectorRef state_bound_multipliers(Index k) const {
    const StageOffsets& s = offsets().stages[k];
    return z.segment(s.x, s.nx);
  }
  ConstVectorRef control_bound_multipliers(Index k) const {
    const StageOffsets& s = offsets().stages[k];
    return z.segment(s.u, s.nu);
  }

 private:
  struct StagePoints {
    Index x, nx, u, nu;
  };

  VectorRef Points(Index begin, Index size) { return x.segment(begin, size); }
  ConstVectorRef Points(Index begin, Index size) const {
    return x.segment(begin, size);
  }

  struct Shape {
    OcpLayout layout;
    OcpOffsets offsets;
    std::vector<StagePoints> stages;
    std::vector<Index> initial_fixed;
    bool all_free;
  };
  const OcpOffsets& offsets() const { return shape_->offsets; }
  Index num_parameters() const {
    return shape_ == nullptr ? 0 : shape_->layout.num_parameters;
  }
  // Copies stage k of `from`, which may be this one, to stage `to`.
  void CopyStage(const Trajectory& from, Index k, Index to);

  std::shared_ptr<const Shape> shape_;  // Null for a general Nlp.
};

}  // namespace slop
