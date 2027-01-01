#include "slop/problem/ocp_problem.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

#include "absl/strings/str_cat.h"

namespace slop {
namespace {

Index NumRows(const std::vector<ConstraintGroup>& groups) {
  Index rows = 0;
  for (const ConstraintGroup& group : groups) rows += group.lower.size();
  return rows;
}

Index NumRows(const std::vector<ResidualGroup>& groups) {
  Index rows = 0;
  for (const ResidualGroup& group : groups) rows += group.size;
  return rows;
}

absl::Status CheckBounds(const std::string& what, const Eigen::VectorXd& lower,
                         const Eigen::VectorXd& upper, Index size) {
  if ((lower.size() != 0 && lower.size() != size) ||
      (upper.size() != 0 && upper.size() != size)) {
    return absl::InvalidArgumentError(
        absl::StrCat(what, ": bounds must be empty or have size ", size));
  }
  if (lower.size() == upper.size() && !(lower.array() <= upper.array()).all()) {
    return absl::InvalidArgumentError(
        absl::StrCat(what, ": a lower bound is above its upper bound"));
  }
  return absl::OkStatus();
}

absl::Status CheckFlat(const std::string& what, const Manifold& manifold,
                       const Eigen::VectorXd& bound) {
  for (Index i = 0; i < bound.size(); ++i) {
    if (std::isfinite(bound[i]) && !manifold.FlatCoordinate(i).has_value()) {
      return absl::InvalidArgumentError(absl::StrCat(
          what, ": coordinate ", i,
          " of the state is not flat, so it cannot have bounds; use a "
          "constraint"));
    }
  }
  return absl::OkStatus();
}

absl::Status CheckStage(const std::string& what, const StageStructure& s) {
  if (s.state == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(what, ": no state"));
  }
  const Index nx = s.state->point_size();
  if (absl::Status status = CheckBounds(what, s.x_lower, s.x_upper, nx);
      !status.ok()) {
    return status;
  }
  if (absl::Status status =
          CheckBounds(what, s.u_lower, s.u_upper, s.num_controls);
      !status.ok()) {
    return status;
  }
  for (const Eigen::VectorXd* bound : {&s.x_lower, &s.x_upper}) {
    if (absl::Status status = CheckFlat(what, *s.state, *bound); !status.ok()) {
      return status;
    }
  }
  for (const ConstraintGroup& group : s.constraints) {
    if (group.lower.size() != group.upper.size()) {
      return absl::InvalidArgumentError(absl::StrCat(
          what, ", ", group.name, ": bounds have different sizes"));
    }
    if (group.hessian.has_value() && !s.constraint_hessian.has_value()) {
      return absl::InvalidArgumentError(
          absl::StrCat(what, ", ", group.name,
                       ": there is a source for its Hessian, but the stage's "
                       "`constraint_hessian` is empty"));
    }
    if (absl::Status status =
            CheckBounds(absl::StrCat(what, ", ", group.name), group.lower,
                        group.upper, group.lower.size());
        !status.ok()) {
      return status;
    }
  }
  return absl::OkStatus();
}

}  // namespace

OcpProblem::OcpProblem(Eigen::VectorXd initial_state)
    : initial_state_(std::move(initial_state)) {}

void OcpProblem::AddStages(const Stage& stage, Index count) {
  for (Index i = 0; i < count; ++i) AddStage(stage.Clone());
}

void OcpProblem::AddStage(std::unique_ptr<Stage> stage) {
  stages_.push_back(std::move(stage));
  if (stages_.size() == 1) UpdateFixed();
}

void OcpProblem::FreeInitialState(const std::vector<Index>& step_coordinates) {
  freed_.insert(freed_.end(), step_coordinates.begin(), step_coordinates.end());
  UpdateFixed();
}

void OcpProblem::FreeInitialState() {
  all_free_ = true;
  UpdateFixed();
}

void OcpProblem::SetParameterBounds(const Bounds& bounds) {
  parameter_bounds_ = bounds;
}

void OcpProblem::UpdateFixed() {
  initial_fixed_.clear();
  if (all_free_ || stages_.empty() || stages_[0] == nullptr ||
      stages_[0]->structure().state == nullptr) {
    return;
  }
  for (Index i = 0; i < stages_[0]->structure().state->tangent_size(); ++i) {
    if (std::find(freed_.begin(), freed_.end(), i) == freed_.end()) {
      initial_fixed_.push_back(i);
    }
  }
}

Index OcpProblem::num_parameters() const {
  return stages_.empty() ? 0 : stages_[0]->structure().num_parameters;
}

absl::Status OcpProblem::Validate() const {
  if (stages_.empty()) {
    return absl::InvalidArgumentError("The problem has no stages");
  }
  for (Index k = 0; k < num_stages(); ++k) {
    const std::string what = absl::StrCat("Stage ", k);
    if (stages_[k] == nullptr) {
      return absl::InvalidArgumentError(absl::StrCat(what, " is null"));
    }
    if (absl::Status status = stages_[k]->Validate(); !status.ok()) {
      return absl::Status(status.code(),
                          absl::StrCat(what, ": ", status.message()));
    }
    const StageStructure& s = stages_[k]->structure();
    if (absl::Status status = CheckStage(what, s); !status.ok()) return status;
    if (s.num_parameters != num_parameters()) {
      return absl::InvalidArgumentError(
          absl::StrCat(what, " has ", s.num_parameters,
                       " parameters, but stage 0 has ", num_parameters()));
    }
    if (k + 1 == num_stages()) {
      if (s.next_state != nullptr) {
        return absl::InvalidArgumentError(
            absl::StrCat(what, " is the last one, so it cannot have dynamics"));
      }
      break;
    }
    if (s.next_state == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat(what, " needs dynamics, since it is not the last one"));
    }
    if (stages_[k + 1] == nullptr) continue;
    const auto& next = stages_[k + 1]->structure().state;
    if (next != nullptr &&
        (next->point_size() != s.next_state->point_size() ||
         next->tangent_size() != s.next_state->tangent_size())) {
      return absl::InvalidArgumentError(absl::StrCat(
          what, " leads to a state of size ", s.next_state->point_size(),
          ", but the next stage has size ", next->point_size()));
    }
  }
  const Manifold& first = *stages_[0]->structure().state;
  if (initial_state_.size() != first.point_size()) {
    return absl::InvalidArgumentError(
        absl::StrCat("The initial state has size ", initial_state_.size(),
                     ", but the first stage needs ", first.point_size()));
  }
  Eigen::VectorXd same(first.point_size());
  first.Integrate(initial_state_, Eigen::VectorXd::Zero(first.tangent_size()),
                  same);
  if (!((same - initial_state_).lpNorm<Eigen::Infinity>() <= 1e-6)) {
    return absl::InvalidArgumentError(
        "The initial state is not a point of the first stage's manifold. "
        "Quaternions must have length 1, and every entry must be finite");
  }
  for (Index i : freed_) {
    if (i < 0 || i >= first.tangent_size()) {
      return absl::InvalidArgumentError(
          absl::StrCat("FreeInitialState: there is no step coordinate ", i));
    }
  }
  if (!parameter_bounds_.lower.Fits(num_parameters()) ||
      !parameter_bounds_.upper.Fits(num_parameters())) {
    return absl::InvalidArgumentError(
        absl::StrCat("Parameter bounds must have size ", num_parameters()));
  }
  return CheckBounds(
      "Parameters", parameter_bounds_.lower.Expand(num_parameters()),
      parameter_bounds_.upper.Expand(num_parameters()), num_parameters());
}

absl::Status OcpProblem::ShiftHorizon(std::unique_ptr<Stage> running,
                                      std::unique_ptr<Stage> final,
                                      const Trajectory* guess) {
  return ShiftHorizonWithUndo(std::move(running), std::move(final), guess)
      .status();
}

absl::StatusOr<OcpProblem::Shifted> OcpProblem::ShiftHorizonWithUndo(
    std::unique_ptr<Stage> running, std::unique_ptr<Stage> final,
    const Trajectory* guess) {
  if (num_stages() < 2) {
    return absl::FailedPreconditionError(
        "Only a problem with two stages or more can be shifted");
  }
  if (running == nullptr) running = stages_[num_stages() - 2]->Clone();
  Shifted shifted{.first = std::move(stages_.front()),
                  .final = nullptr,
                  .initial_state = initial_state_};
  stages_.erase(stages_.begin());
  if (final != nullptr) {
    shifted.final = std::exchange(stages_.back(), std::move(final));
  }
  stages_.insert(stages_.end() - 1, std::move(running));

  const auto& state = stages_[0]->structure().state;
  if (state != nullptr && state->point_size() != initial_state_.size() &&
      guess != nullptr && guess->num_stages() > 0) {
    initial_state_ = guess->state(0);
  }
  UpdateFixed();
  absl::Status status = Validate();
  if (status.ok()) return shifted;
  UndoShift(std::move(shifted));
  return status;
}

void OcpProblem::UndoShift(Shifted shifted) {
  stages_.erase(stages_.end() - 2);
  if (shifted.final != nullptr) stages_.back() = std::move(shifted.final);
  stages_.insert(stages_.begin(), std::move(shifted.first));
  initial_state_ = std::move(shifted.initial_state);
  UpdateFixed();
}

OcpLayout OcpProblem::layout() const {
  OcpLayout layout;
  layout.num_initial_rows = static_cast<Index>(initial_fixed_.size());
  layout.num_parameters = num_parameters();
  for (const auto& stage : stages_) {
    const StageStructure& s = stage->structure();
    layout.stages.push_back({.num_states = s.state->tangent_size(),
                             .num_controls = s.num_controls,
                             .num_constraints = NumRows(s.constraints),
                             .num_residuals = NumRows(s.residuals)});
  }
  return layout;
}

OcpProblem OcpProblem::Clone() const {
  OcpProblem copy(initial_state_);
  copy.all_free_ = all_free_;
  copy.freed_ = freed_;
  copy.initial_fixed_ = initial_fixed_;
  copy.parameter_bounds_ = parameter_bounds_;
  for (const std::unique_ptr<Stage>& stage : stages_) {
    copy.stages_.push_back(stage == nullptr ? nullptr : stage->Clone());
  }
  return copy;
}

Trajectory OcpProblem::MakeTrajectory() const {
  std::vector<Index> sizes;
  for (const auto& stage : stages_) {
    sizes.push_back(stage->structure().state->point_size());
  }
  Trajectory result(layout(), sizes, initial_fixed_, all_free_);
  for (Index k = 0; k < num_stages(); ++k) {
    if (sizes[k] == initial_state_.size()) result.state(k) = initial_state_;
  }
  return result;
}

}  // namespace slop
