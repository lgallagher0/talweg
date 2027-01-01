// The trust-region mechanism of Fletcher and Leyffer (2002).

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

#include "slop/algorithms/sqp/sqp.h"

namespace slop {
namespace {

class TrustRegionMechanism final : public StepMechanism {
 public:
  explicit TrustRegionMechanism(const TrustRegion& options)
      : options_(options) {}

  // Advance then starts from state.radius, if it is set, so that nested loops
  // go on with the same radius.
  void Reset() override {
    is_new_ = true;
    tiny_ = 0;
  }

  AdvanceStatus Advance(SolverState& state) override {
    if (is_new_) {
      radius_ = state.radius > 0.0 ? state.radius : options_.initial_radius;
      is_new_ = false;
    }
    // A radius that shrank to nothing says little about the next point.
    radius_ = std::clamp(radius_, kLeastFirstRadius, options_.max_radius);
    const Measures& current = state.current.measures;
    AdvanceStatus giving_up = AdvanceStatus::kNoStep;
    while (true) {
      state.radius = radius_;
      switch (
          state.step_solver->Compute({.radius = radius_}, state, &state.step)) {
        case StepStatus::kOk:
          break;
        case StepStatus::kInfeasible:
          return AdvanceStatus::kInfeasible;
        case StepStatus::kIndefinite:
        case StepStatus::kFailed:
          giving_up = AdvanceStatus::kFailed;
          if (!Shrink(options_.shrink * radius_)) return giving_up;
          continue;
      }
      const Step& step = state.step;
      const double length =
          step.dx.cwiseQuotient(state.evaluator->info().step_size)
              .lpNorm<Eigen::Infinity>();
      const StepModel model = Promise(step.model);
      state.acceptance->StartStep(current, model);

      // Such a step changes nothing but multipliers, so tests are useless.
      tiny_ = IsTiny(state) ? tiny_ + 1 : 0;
      if (tiny_ > 0 && tiny_ <= kMaxTinySteps && EvaluateTrial(state, step) &&
          EvaluateTrialDerivatives(state)) {
        ReportTrial(state, {.accepted = true}, 1.0);
        state.step_length = 1.0;
        return AdvanceStatus::kAccepted;
      }

      Verdict verdict = Try(state, step, model);
      ReportTrial(state, verdict, 1.0);
      const bool is_undefined = verdict.reason == RejectReason::kUndefined;
      const double violation = Violation(state, state.trial);
      if (!verdict.accepted && !is_undefined && violation > 0.0 &&
          violation >= Violation(state, state.current)) {
        verdict = Correct(state, model);
      }
      if (verdict.accepted) {
        state.step_length = 1.0;
        state.acceptance->Accept(current, state.trial.measures, model, 1.0);
        if (step.at_radius) radius_ *= options_.grow;
        return AdvanceStatus::kAccepted;
      }
      const double shrink =
          is_undefined ? 0.2 * options_.shrink : options_.shrink;
      giving_up = AdvanceStatus::kNoStep;
      if (!Shrink(shrink * std::min(radius_, length))) return giving_up;
    }
  }

 private:
  static constexpr double kMinRadius = 1e-9;
  static constexpr double kLeastFirstRadius = 1e-4;
  static constexpr int kMaxTinySteps = 5;

  bool Shrink(double radius) {
    radius_ = radius;
    return radius_ >= kMinRadius;
  }

  // The whole decrease that the QP predicts, for tests that look at the linear
  // part only.
  static StepModel Promise(const StepModel& model) {
    return {.linear = -model.Decrease(1.0),
            .quadratic = 0.0,
            .infeasibility = model.infeasibility};
  }

  static bool IsTiny(const SolverState& state) {
    constexpr double kTiny = 10.0 * std::numeric_limits<double>::epsilon();
    const ProblemInfo& info = state.evaluator->info();
    if (state.current.measures.infeasibility > 1e-4) return false;
    for (Index j = 0; j < info.num_steps; ++j) {
      const Index p = info.point_of_step[j];
      const double size = p < 0 ? 0.0 : std::abs(state.current.iterate.x[p]);
      if (!(std::abs(state.step.dx[j]) <= kTiny * (1.0 + size))) return false;
    }
    return true;
  }

  // Of all rows that a correction can help with: soft L1 rows are in phi.
  static double Violation(const SolverState& state, const Point& at) {
    const auto& rows = state.formulation->treatments();
    double sum = at.measures.infeasibility;
    for (size_t i = 0; i < rows.size(); ++i) {
      if (rows[i].method == RowMethod::kPenalized) {
        sum += rows[i].weight * std::abs(at.iterate.Residual(at.values, i));
      }
    }
    return sum;
  }

  static bool EvaluateTrial(SolverState& state, const Step& step) {
    return slop::EvaluateTrial(state, step, 1.0, 1.0);
  }

  static Verdict Try(SolverState& state, const Step& step,
                     const StepModel& model) {
    const Verdict undefined{.accepted = false,
                            .reason = RejectReason::kUndefined};
    if (!EvaluateTrial(state, step)) return undefined;
    const Verdict verdict = state.acceptance->Test(
        state.current.measures, state.trial.measures, model, 1.0);
    if (verdict.accepted && !EvaluateTrialDerivatives(state)) return undefined;
    return verdict;
  }

  // Tests corrected steps against the promise of the original one.
  Verdict Correct(SolverState& state, const StepModel& model) {
    Verdict verdict;
    if (corrected_.dx.size() != state.step.dx.size()) corrected_ = state.step;
    rows_ = state.trial.values.rows - state.step.jacobian_dx;
    double violation = Violation(state, state.trial);
    for (int k = 0; k < options_.max_corrections; ++k) {
      ++state.stats->corrections;
      if (state.step_solver->Correct(rows_, state, &corrected_) !=
          StepStatus::kOk) {
        return verdict;
      }
      verdict = Try(state, corrected_, model);
      ReportTrial(state, verdict, 1.0, /*is_correction=*/true);
      if (verdict.accepted || verdict.reason == RejectReason::kUndefined ||
          Violation(state, state.trial) > 0.25 * violation) {
        return verdict;
      }
      violation = Violation(state, state.trial);
      rows_ = state.trial.values.rows - corrected_.jacobian_dx;
    }
    return verdict;
  }

  TrustRegion options_;
  double radius_ = 0.0;
  bool is_new_ = true;
  int tiny_ = 0;  // Tiny steps in a row.
  Step corrected_;
  Eigen::VectorXd rows_;
};

}  // namespace

std::unique_ptr<StepMechanism> MakeTrustRegion(const TrustRegion& options) {
  return std::make_unique<TrustRegionMechanism>(options);
}

}  // namespace slop
