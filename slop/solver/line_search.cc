// A backtracking line search with second-order corrections.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

#include "slop/solver/newton.h"

namespace slop {
namespace {

class LineSearchMechanism final : public StepMechanism {
 public:
  explicit LineSearchMechanism(const LineSearch& options) : options_(options) {}

  void Reset() override { least_shift_ = 0.0; }

  // The smallest shift that makes an indefinite Hessian usable leaves a
  // direction of almost no curvature, and then a step that is far too long. So
  // the shift rises after a short step and falls slowly after others, as in
  // Tassa et al. (2012). It has to start from nothing too: Gauss-Newton
  // matrices are never indefinite, but can be almost singular. With a
  // relaxation, and rows that it can relax, this is not needed: the relaxation
  // takes over when steps fail.
  AdvanceStatus Advance(SolverState& state) override {
    const AdvanceStatus status = TakeStep(state);
    if (state.relaxation != nullptr && state.evaluator->info().num_rows > 0) {
      return status;
    }
    if (status != AdvanceStatus::kAccepted) return status;
    if (state.step_length < kPoorStep) {
      least_shift_ =
          std::min(kShiftGrowth * std::max(state.step.shift, kLeastShift),
                   kLargestShift);
    } else {
      least_shift_ /= kShiftDecay;
      if (least_shift_ < kLeastShift) least_shift_ = 0.0;
    }
    return status;
  }

 private:
  static constexpr double kMinStep = 1e-12;
  static constexpr double kShortStep = 1e-3;
  static constexpr double kPoorStep = 0.25;
  static constexpr double kFirstShift = 1e-4;
  static constexpr double kLeastShift = 1e-6;
  static constexpr double kShiftGrowth = 8.0;
  static constexpr double kShiftDecay = 3.0;
  static constexpr double kLargestShift = 1e10;

  AdvanceStatus TakeStep(SolverState& state) {
    switch (state.step_solver->Compute({.min_shift = least_shift_}, state,
                                       &state.step)) {
      case StepStatus::kOk:
        break;
      case StepStatus::kInfeasible:
        return AdvanceStatus::kInfeasible;
      case StepStatus::kIndefinite:
      case StepStatus::kFailed:
        return AdvanceStatus::kFailed;
    }
    state.acceptance->StartStep(state.current.measures, state.step.model);
    if (state.relaxation != nullptr) return Search(state, /*last=*/true);
    // With nothing to fall back on, a short step says that the full one went
    // far along a direction of almost no curvature. A shift turns it.
    double shift = state.step.shift;
    for (bool last = shift >= kLargestShift;;) {
      const AdvanceStatus status = Search(state, last);
      if (status != AdvanceStatus::kNoStep || last) return status;
      shift = std::max(kFirstShift, kShiftGrowth * shift);
      if (state.step_solver->Compute({.min_shift = shift}, state,
                                     &state.step) != StepStatus::kOk) {
        return AdvanceStatus::kFailed;
      }
      // A step solver that does not shift returns the same step again.
      last = state.step.shift < shift || state.step.shift >= kLargestShift;
      shift = state.step.shift;
    }
  }

  // Unless this is the `last` search, another shift follows if only short steps
  // are left.
  AdvanceStatus Search(SolverState& state, bool last) {
    const Step& step = state.step;
    const Measures& current = state.current.measures;
    // A box policy can switch active sets along the linear rollout. If
    // the resulting direction is uphill with no dynamics gaps to close,
    // retry with more regularization before simulating any trials.
    if (step.box_gains && current.infeasibility <= kNegligibleInfeasibility &&
        step.model.linear > 0 && !last)
      return AdvanceStatus::kNoStep;
    const double smallest =
        std::max(last ? kMinStep : kShortStep,
                 state.acceptance->MinStep(current, step.model));
    double alpha = step.max_primal;
    for (bool first = true;; first = false) {
      const Verdict verdict = Try(state, step, alpha, step.model, alpha);
      ReportTrial(state, verdict, alpha);
      if (verdict.accepted) {
        state.step_length = alpha;
        state.acceptance->Accept(current, state.trial.measures, step.model,
                                 alpha);
        return AdvanceStatus::kAccepted;
      }
      // A correction helps when the constraints' curvature spoiled the step.
      if (first && verdict.reason != RejectReason::kUndefined &&
          options_.max_corrections > 0 &&
          ((state.trial.measures.infeasibility >= current.infeasibility &&
            state.trial.measures.infeasibility > 0.0) ||
           HasPenaltyRows(state)) &&
          Correct(state, alpha)) {
        return AdvanceStatus::kAccepted;
      }
      alpha *= options_.shrink;
      if (!(alpha >= smallest)) return AdvanceStatus::kNoStep;
    }
  }

  // Whether the violation of some rows is part of phi instead of the
  // infeasibility.
  static bool HasPenaltyRows(const SolverState& state) {
    const auto& treatments = state.formulation->treatments();
    return std::any_of(treatments.begin(), treatments.end(),
                       [](const RowTreatment& row) {
                         return row.method == RowMethod::kAugmentedLagrangian;
                       });
  }

  // Tests corrected steps against the promise of the original one.
  bool Correct(SolverState& state, double alpha) {
    if (corrected_.dx.size() != state.step.dx.size()) corrected_ = state.step;
    double infeasibility = state.trial.measures.infeasibility;
    double objective = state.trial.measures.objective;
    const bool penalties = HasPenaltyRows(state);
    rows_ = state.trial.values.rows - alpha * state.step.jacobian_dx;
    for (int k = 0; k < options_.max_corrections; ++k) {
      ++state.stats->corrections;
      if (state.step_solver->Correct(rows_, state, &corrected_) !=
          StepStatus::kOk) {
        return false;
      }
      const double primal = corrected_.max_primal;
      const Verdict verdict =
          Try(state, corrected_, primal, state.step.model, alpha);
      ReportTrial(state, verdict, primal, /*is_correction=*/true);
      if (verdict.accepted) {
        state.step_length = primal;
        state.acceptance->Accept(state.current.measures, state.trial.measures,
                                 state.step.model, alpha);
        return true;
      }
      if (verdict.reason == RejectReason::kUndefined ||
          (state.trial.measures.infeasibility > 0.99 * infeasibility &&
           !(penalties && state.trial.measures.objective < objective))) {
        return false;
      }
      objective = state.trial.measures.objective;
      infeasibility = state.trial.measures.infeasibility;
      rows_ = state.trial.values.rows - primal * corrected_.jacobian_dx;
    }
    return false;
  }

  // Evaluates a trial point and tests it against `model` at `alpha`. An
  // accepted point has derivatives.
  static Verdict Try(SolverState& state, const Step& step, double primal,
                     const StepModel& model, double alpha) {
    const Verdict undefined{.accepted = false,
                            .reason = RejectReason::kUndefined};
    if (!EvaluateTrial(state, step, primal, step.max_dual)) return undefined;
    const Verdict verdict = state.acceptance->Test(
        state.current.measures, state.trial.measures, model, alpha);
    if (verdict.accepted && !EvaluateTrialDerivatives(state)) return undefined;
    return verdict;
  }

  LineSearch options_;
  double least_shift_ = 0.0;  // For the next step.
  Step corrected_;
  Eigen::VectorXd rows_;
};

}  // namespace

std::unique_ptr<StepMechanism> MakeLineSearch(const LineSearch& options) {
  return std::make_unique<LineSearchMechanism>(options);
}

}  // namespace slop
