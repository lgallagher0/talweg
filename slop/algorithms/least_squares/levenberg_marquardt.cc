// Levenberg-Marquardt: a bad step is computed again with more damping. Steps
// are only shortened to stay inside a barrier, or where damping cannot do it.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <variant>

#include "slop/algorithms/augmented_lagrangian/augmented_lagrangian.h"
#include "slop/solver/convergence.h"

namespace slop {
namespace {

// Changes of the objective below this share of it may be roundoff.
constexpr double kRoundoff = 1e-12;
// The most steps in a row that are accepted although roundoff hides whether the
// objective fell. If the solver has not converged by then, it is as close as
// roundoff allows.
constexpr int kMaxTrusted = 10;
// Once steps are this small and change the objective by roundoff only, a
// gradient at most this many times what the rounding of the variables alone
// puts into it is as good as zero. A large bundle adjustment often cannot pass
// an absolute test: a camera 500 m from the origin turns the last digit of its
// angles into 1e-10 pixels, and thousands of them add up, each times a
// derivative near 1e4.
constexpr double kMaxNoiseRatio = 4.0;
constexpr double kSmallStep = 1e-8;
// Above this gain ratio, a step is less than half as long as it should be.
constexpr double kLongRatio = 1.5;
constexpr double kMaxStretch = 20.0;
// Of the cost, in a step that may be made longer.
constexpr double kMaxDecrease = 1e-4;
// An accepted step below this gain ratio is corrected too. Otherwise the
// damping settles where every step is just good enough, and tiny.
constexpr double kPoorRatio = 0.75;
// A correction replaces an accepted step only if it adds this much to the gain
// ratio. Without this, corrections that hardly matter keep some problems from
// converging.
constexpr double kMinGain = 0.1;
// Of the longest step allowed, where damping does not help. A direction that
// needs shorter ones leads nowhere.
constexpr double kShortestStep = 1e-3;

class LevenbergMarquardtMechanism final : public StepMechanism {
 public:
  explicit LevenbergMarquardtMechanism(const LevenbergMarquardt& options)
      : options_(options), damping_(options.initial_damping) {}

  // Not called between inner solves, so damping carries over.
  void Reset() override {
    damping_ = options_.initial_damping;
    growth_ = 2.0;
    trusted_ = 0;
    is_small_ = false;
    noise_ = -1.0;
  }

  AdvanceStatus Advance(SolverState& state) override {
    const Measures& current = state.current.measures;
    const bool has_rows = !state.formulation->treatments().empty();
    if (is_small_ && OnlyGradientIsLeft(state) && IsGradientNoise(state)) {
      state.stop = SolveStatus::kConverged;
      return AdvanceStatus::kNoStep;
    }
    double first_damping = 0.0;  // The first that gave a step.
    while (damping_ <= options_.max_damping) {
      state.damping = damping_;
      switch (state.step_solver->Compute({.damping = damping_}, state,
                                         &state.step)) {
        case StepStatus::kOk:
          break;
        case StepStatus::kIndefinite:
          Raise();
          continue;
        case StepStatus::kInfeasible:
          return AdvanceStatus::kInfeasible;
        case StepStatus::kFailed:
          return AdvanceStatus::kFailed;
      }
      if (first_damping == 0.0) first_damping = damping_;
      const Step& step = state.step;
      state.acceptance->StartStep(current, step.model);
      const double alpha = step.max_primal;
      Trial trial = Try(state, step, alpha, alpha);
      ReportTrial(state, trial.verdict, alpha);
      if (IsPoor(trial) && Correct(state, alpha)) {
        const double primal = corrected_.max_primal;
        const Trial other = Try(state, corrected_, primal, alpha);
        ReportTrial(state, other.verdict, primal, /*is_correction=*/true);
        if (trial.verdict.accepted &&
            !(other.verdict.accepted && other.ratio > trial.ratio + kMinGain)) {
          trial = Try(state, step, alpha, alpha);  // Back to the first step.
        } else {
          trial = other;
        }
      }
      double primal = alpha;
      if (trial.verdict.accepted && !has_rows && alpha == 1.0) {
        primal = Stretch(state, trial);
      }
      if (trial.verdict.accepted && !EvaluateTrialDerivatives(state)) {
        // Known only now, since they are not worth computing for a step that a
        // correction may replace. So this trial is reported once more.
        trial.verdict.accepted = false;
        trial.verdict.reason = RejectReason::kUndefined;
        ReportTrial(state, trial.verdict, alpha);
      }
      if (trial.verdict.accepted) {
        const double size = state.current.iterate.x.lpNorm<Eigen::Infinity>();
        const double moved =
            primal * step.dx.lpNorm<Eigen::Infinity>() / (1.0 + size);
        is_small_ = trial.roundoff && !has_rows && moved <= kSmallStep;
        // Nielsen's rule: down to a third after a good step, up to twice
        // after a poor one. Roundoff says nothing about the model. If damping
        // kept falling, noise would move the variables ever further along
        // directions that the residuals leave free. With constraints it may
        // fall, since their multipliers need it for the last digits.
        if (!trial.roundoff || has_rows) {
          const double miss = 2.0 * std::min(trial.ratio, 1.0) - 1.0;
          damping_ = std::clamp(
              damping_ * std::max(1.0 / 3.0, 1.0 - miss * miss * miss),
              options_.min_damping, options_.max_damping);
        }
        growth_ = 2.0;
        trusted_ = trial.roundoff ? trusted_ + 1 : 0;
        state.step_length = primal;
        state.acceptance->Accept(current, state.trial.measures, step.model,
                                 alpha);
        return AdvanceStatus::kAccepted;
      }
      Raise();
    }
    trusted_ = 0;
    if (first_damping > 0.0 && HasUndampedSlacks(state) &&
        Shorten(state, first_damping)) {
      damping_ = first_damping;
      growth_ = 2.0;
      return AdvanceStatus::kAccepted;
    }
    // Leaves room to go on if the inner problem changes.
    damping_ = options_.max_damping;
    return AdvanceStatus::kNoStep;
  }

 private:
  struct Trial {
    Verdict verdict{.accepted = false, .reason = RejectReason::kUndefined};
    double ratio = -1.0;
    bool roundoff = false;
  };

  // Whether a correction may help: the step was undone by curvature, or nearly.
  static bool IsPoor(const Trial& trial) {
    return trial.verdict.accepted
               ? trial.ratio < kPoorRatio
               : trial.verdict.reason == RejectReason::kInsufficientDecrease;
  }

  // Whether damping may fail to shorten steps. However small it makes dx, the
  // slacks of a barrier still move to where their rows are, perhaps into a
  // bound. At infeasible points a relaxation does better than short steps.
  static bool HasUndampedSlacks(const SolverState& state) {
    return std::holds_alternative<Barrier>(state.config->inequalities) &&
           !state.formulation->treatments().empty() &&
           (state.relaxation == nullptr ||
            state.residuals.primal <= state.config->tolerances.primal);
  }

  // Goes a part of the way with the given damping. Returns whether a step was
  // accepted.
  bool Shorten(SolverState& state, double damping) {
    state.damping = damping;
    if (state.step_solver->Compute({.damping = damping}, state, &state.step) !=
        StepStatus::kOk) {
      return false;
    }
    const Step& step = state.step;
    const Measures& current = state.current.measures;
    state.acceptance->StartStep(current, step.model);
    const double shortest =
        std::max(kShortestStep * step.max_primal,
                 state.acceptance->MinStep(current, step.model));
    // The full step was tried before.
    for (double alpha = 0.5 * step.max_primal; alpha >= shortest;
         alpha *= 0.5) {
      if (std::chrono::steady_clock::now() >= state.deadline) return false;
      Verdict verdict{.accepted = false, .reason = RejectReason::kUndefined};
      if (EvaluateTrial(state, step, alpha, step.max_dual)) {
        verdict = state.acceptance->Test(current, state.trial.measures,
                                         step.model, alpha);
        if (verdict.accepted && !EvaluateTrialDerivatives(state)) {
          verdict = {.accepted = false, .reason = RejectReason::kUndefined};
        }
      }
      ReportTrial(state, verdict, alpha);
      if (!verdict.accepted) continue;
      state.step_length = alpha;
      state.acceptance->Accept(current, state.trial.measures, step.model,
                               alpha);
      return true;
    }
    return false;
  }

  // Makes an accepted full step longer if the cost says that it is too short.
  // Returns how long it is now, and leaves that point in state.trial.
  //
  // Along a step that minimizes a quadratic model, the actual decrease over the
  // predicted one is 2 - c, where c is the true curvature over that of the
  // model. The minimum is then 1 / c steps away. With robust losses c can be
  // small: the model leaves out that outliers have no curvature along their
  // residuals, or a negative one. Without this, bundle adjustment with outliers
  // can go only a tenth of the way in every step.
  // Far from a solution, the least cost along a step is not worth following.
  double Stretch(SolverState& state, const Trial& trial) {
    const double limit =
        kMaxDecrease * std::abs(state.current.measures.objective);
    if (!(trial.ratio > kLongRatio && trial.verdict.actual <= limit)) {
      return 1.0;
    }
    const double length = 1.0 / std::max(2.0 - trial.ratio, 1.0 / kMaxStretch);
    const double objective = state.trial.measures.objective;
    if (EvaluateTrial(state, state.step, length, state.step.max_dual) &&
        state.trial.measures.objective < objective) {
      return length;
    }
    // Worked before, so it works again.
    (void)EvaluateTrial(state, state.step, 1.0, state.step.max_dual);
    return 1.0;
  }

  // Tests a step against the promise of the uncorrected one.
  Trial Try(SolverState& state, const Step& step, double primal, double alpha) {
    const Measures& current = state.current.measures;
    Trial trial;
    if (!EvaluateTrial(state, step, primal, step.max_dual)) return trial;
    Verdict& verdict = trial.verdict;
    verdict = state.acceptance->Test(current, state.trial.measures,
                                     state.step.model, alpha);
    trial.roundoff = trusted_ < kMaxTrusted && IsRoundoff(current, verdict);
    if (trial.roundoff) {
      // The model is more accurate than the measured difference.
      verdict.accepted = true;
      verdict.reason = RejectReason::kNone;
      trial.ratio = 1.0;
    } else {
      trial.ratio = GainRatio(verdict);
    }
    if (verdict.accepted && !(trial.ratio >= options_.min_gain_ratio)) {
      verdict.accepted = false;
      verdict.reason = RejectReason::kInsufficientDecrease;
    }
    return trial;
  }

  // A second-order correction. Where constraints curve, a step along them
  // leaves them by about its size squared, which costs rho times the square of
  // that. Without this, a large rho allows tiny steps only, whatever the
  // damping.
  bool Correct(SolverState& state, double alpha) {
    const auto& treatments = state.formulation->treatments();
    if (std::none_of(treatments.begin(), treatments.end(),
                     [](const RowTreatment& row) {
                       return row.method == RowMethod::kExact ||
                              row.method == RowMethod::kAugmentedLagrangian;
                     })) {
      return false;
    }
    if (corrected_.dx.size() != state.step.dx.size()) corrected_ = state.step;
    ++state.stats->corrections;
    rows_ = state.trial.values.rows - alpha * state.step.jacobian_dx;
    return state.step_solver->Correct(rows_, state, &corrected_) ==
           StepStatus::kOk;
  }

  // Whether all residuals but that of the gradient pass. With penalized bounds,
  // the gradient of an inner problem vanishes outside of them.
  static bool OnlyGradientIsLeft(const SolverState& state) {
    KktResiduals rest = state.residuals;
    rest.dual = 0.0;
    return Passes(rest, state.config->tolerances);
  }

  // Whether the gradient is no larger than what moving every variable to the
  // next number, up or down, changes about it. No representable point can then
  // be expected to do better.
  bool IsGradientNoise(SolverState& state) {
    const ProblemInfo& info = state.evaluator->info();
    double size = 0.0;
    for (Index j = 0; j < info.num_steps; ++j) {
      if (info.fixed[j]) continue;
      size = std::max(size, std::abs(state.lagrangian_gradient[j]));
    }
    // Found once per solve, since the point hardly moves any more.
    if (noise_ < 0.0) noise_ = GradientNoise(state);
    return size <= kMaxNoiseRatio * noise_;
  }

  double GradientNoise(SolverState& state) {
    const ProblemInfo& info = state.evaluator->info();
    const Eigen::VectorXd& x = state.current.iterate.x;
    gradient_ = state.evaluator->derivatives().gradient;
    Eigen::VectorXd& moved = state.trial.iterate.x;
    unsigned bits = 1;  // A fixed sequence without a pattern.
    for (Index p = 0; p < x.size(); ++p) {
      bits = bits * 1664525u + 1013904223u;
      moved[p] = std::nextafter(x[p], bits >> 31 ? kInfinity : -kInfinity);
    }
    for (Index j = 0; j < info.num_steps; ++j) {
      if (info.fixed[j]) {
        moved[info.point_of_step[j]] = x[info.point_of_step[j]];
      }
    }
    double noise = 0.0;
    if (state.evaluator->EvaluateDerivatives(moved)) {
      const Eigen::VectorXd& other = state.evaluator->derivatives().gradient;
      for (Index j = 0; j < info.num_steps; ++j) {
        if (info.fixed[j]) continue;
        noise = std::max(noise, std::abs(other[j] - gradient_[j]));
      }
    }
    // Restores the derivatives of the current point, which were defined before.
    (void)state.evaluator->EvaluateDerivatives(x);
    return noise;
  }

  void Raise() {
    damping_ *= growth_;
    growth_ *= 2.0;
  }

  // Whether both decreases drown in roundoff. A residual is the difference of
  // a model and data that may be far larger than it, so its roundoff is far
  // above that of the objective.
  static bool IsRoundoff(const Measures& current, const Verdict& verdict) {
    const double limit = kRoundoff * std::abs(current.objective);
    return std::abs(verdict.predicted) <= limit &&
           std::abs(verdict.actual) <= limit;
  }

  // Actual over predicted decrease.
  static double GainRatio(const Verdict& verdict) {
    if (!(verdict.predicted > 0.0)) return -1.0;
    return verdict.actual / verdict.predicted;
  }

  LevenbergMarquardt options_;
  double damping_;
  double growth_ = 2.0;  // Of the next increase.
  Step corrected_;
  Eigen::VectorXd rows_;
  Eigen::VectorXd gradient_;
  int trusted_ = 0;        // Steps in a row whose decrease was roundoff.
  bool is_small_ = false;  // The last step. See kSmallStep.
  double noise_ = -1.0;    // In the gradient. Negative until measured.
};

}  // namespace

std::unique_ptr<StepMechanism> MakeLevenbergMarquardt(
    const LevenbergMarquardt& options) {
  return std::make_unique<LevenbergMarquardtMechanism>(options);
}

}  // namespace slop
