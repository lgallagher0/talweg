#pragma once

#include <memory>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "slop/core/layout.h"
#include "slop/core/types.h"
#include "slop/problem/bounds.h"
#include "slop/problem/nlp.h"
#include "slop/problem/stage.h"
#include "slop/problem/trajectory.h"

namespace slop {

// Stages in order, and the initial state.
class OcpProblem {
 public:
  // By default the first state is fixed to the point `initial_state`.
  explicit OcpProblem(Eigen::VectorXd initial_state);

  // Appends `count` clones of `stage`.
  void AddStages(const Stage& stage, Index count);
  void AddStage(std::unique_ptr<Stage> stage);

  // Lets the solver choose these step coordinates of the first state. Calls add
  // up. Without arguments it chooses all of them, including new ones if a shift
  // of the horizon changes the size of the first state. MakeTrajectory still
  // starts from the constructor's point. Call before MakeTrajectory and
  // Solver::Create.
  //
  // State bounds of stage 0 apply to free coordinates only. Fixed ones ignore
  // them, even if the initial state violates them. Constraints of stage 0 have
  // no such exception.
  void FreeInitialState(const std::vector<Index>& step_coordinates);
  void FreeInitialState();

  // The parameters are unbounded by default.
  void SetParameterBounds(const Bounds& bounds);

  // Every problem with the description that structure alone can show, including
  // each stage's own Validate(). Solver::Create calls it. layout()
  // and MakeTrajectory() need it to be OK.
  absl::Status Validate() const;

  Index num_stages() const { return static_cast<Index>(stages_.size()); }
  Stage& stage(Index k) { return *stages_[k]; }
  const Stage& stage(Index k) const { return *stages_[k]; }

  const Eigen::VectorXd& initial_state() const { return initial_state_; }
  void set_initial_state(const ConstVectorRef& value) {
    initial_state_ = value;
  }
  // Fixed step coordinates of the first state, sorted. Row i of the initial
  // rows is entry initial_fixed()[i] of Difference(initial_state, x_0).
  const std::vector<Index>& initial_fixed() const { return initial_fixed_; }
  Index num_parameters() const;
  const Bounds& parameter_bounds() const { return parameter_bounds_; }

  // Moves every stage one step earlier and drops the first. `running` becomes
  // the last running stage, or a copy of the one that is there. `final`
  // replaces the final stage, which otherwise stays in place. If the result
  // would not be valid, says why and changes nothing. The initial state stays
  // as it is, so set the new one afterwards. If the size of the first state
  // changes, it is taken from `guess`, which must be shifted already.
  absl::Status ShiftHorizon(std::unique_ptr<Stage> running = nullptr,
                            std::unique_ptr<Stage> final = nullptr,
                            const Trajectory* guess = nullptr);
  // The same, but keeps what it removes, to take it back.
  struct Shifted {
    std::unique_ptr<Stage> first;
    std::unique_ptr<Stage> final;  // Null if it stayed.
    Eigen::VectorXd initial_state;
  };
  absl::StatusOr<Shifted> ShiftHorizonWithUndo(std::unique_ptr<Stage> running,
                                               std::unique_ptr<Stage> final,
                                               const Trajectory* guess);
  void UndoShift(Shifted shifted);

  OcpLayout layout() const;

  // Clones every stage.
  OcpProblem Clone() const;

  // A guess to fill in. States hold the initial state where the size matches
  // and zero otherwise. Controls and parameters are zero.
  Trajectory MakeTrajectory() const;

 private:
  Eigen::VectorXd initial_state_;
  bool all_free_ = false;
  std::vector<Index> freed_;
  std::vector<Index> initial_fixed_;
  std::vector<std::unique_ptr<Stage>> stages_;
  Bounds parameter_bounds_;

  void UpdateFixed();
};

// Presents a control problem as an Nlp with an OcpLayout, for comparison with
// other solvers. Slop's own solver does not need it: it accepts an OcpProblem
// directly with every method.
//
// The result supplies every derivative itself, those that a stage leaves to
// finite differences included. It has a Hessian if any stage supplies a part of
// one; parts that no stage supplies are left out. If the problem is not valid,
// the result's Validate() says why, and nothing else may be called.
std::unique_ptr<Nlp> AsNlp(OcpProblem problem);

}  // namespace slop
