#include "slop/algorithms/globalization/filter.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace slop {
namespace {

// Multiplies the step length of (23), so that restoration is not called too
// early.
constexpr double kMinStepFactor = 0.05;

class FilterAcceptance final : public StepAcceptance {
 public:
  explicit FilterAcceptance(const Filter& options) : options_(options) {
    entries_.reserve(64);
  }

  void Reset(const Measures& current) override {
    entries_.clear();
    const double size = std::max(1.0, current.infeasibility);
    largest_ = options_.max_infeasibility * size;
    small_ = options_.min_infeasibility * size;
  }

  Verdict Test(const Measures& current, const Measures& trial,
               const StepModel& model, double alpha) const override {
    Verdict verdict;
    verdict.predicted = model.Decrease(alpha);
    verdict.actual = current.objective - trial.objective;
    // Written so that NaN is rejected.
    if (!(trial.infeasibility <= largest_) || !IsAcceptable(trial)) {
      verdict.reason = RejectReason::kFilter;
      return verdict;
    }
    if (current.infeasibility <= small_ &&
                IsObjectiveStep(current, model, alpha)
            ? HasArmijoDecrease(current, trial, model, alpha)
            : HasMargin(current, trial)) {
      verdict.accepted = true;
    } else {
      verdict.reason = RejectReason::kInsufficientDecrease;
    }
    return verdict;
  }

  void Accept(const Measures& current, const Measures& trial,
              const StepModel& model, double alpha) override {
    if (!IsObjectiveStep(current, model, alpha) ||
        !HasArmijoDecrease(current, trial, model, alpha)) {
      Add(current);
    }
  }

  double MinStep(const Measures& current,
                 const StepModel& model) const override {
    double step = options_.infeasibility_margin;
    const double theta = current.infeasibility;
    if (const double fall = -model.linear; fall > 0.0) {
      step = std::min(step, options_.objective_margin * theta / fall);
      if (theta <= small_) {
        step = std::min(
            step, SwitchingLevel(theta) / std::pow(fall, ObjectivePower()));
      }
    }
    return kMinStepFactor * step;
  }

  void StartRestoration(const Measures& current) override { Add(current); }

  bool AcceptsAfterRestoration(const Measures& /*current*/,
                               const Measures& trial) const override {
    return trial.infeasibility <= largest_ && std::isfinite(trial.objective) &&
           IsAcceptable(trial);
  }

 private:
  double ObjectivePower() const { return options_.switching_objective_power; }
  double SwitchingLevel(double theta) const {
    return options_.switching_factor *
           std::pow(theta, options_.switching_infeasibility_power);
  }

  // The switching condition (19).
  bool IsObjectiveStep(const Measures& current, const StepModel& model,
                       double alpha) const {
    return model.linear < 0.0 &&
           alpha * std::pow(-model.linear, ObjectivePower()) >
               SwitchingLevel(current.infeasibility);
  }

  // a <= b, up to roundoff in values as large as `size`.
  static bool AtMost(double a, double b, double size) {
    return a - b <= 10.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(size));
  }

  bool HasArmijoDecrease(const Measures& current, const Measures& trial,
                         const StepModel& model, double alpha) const {
    return AtMost(trial.objective,
                  current.objective + options_.armijo * alpha * model.linear,
                  current.objective);
  }

  bool HasMargin(const Measures& current, const Measures& trial) const {
    const double theta = current.infeasibility;
    return AtMost(trial.infeasibility,
                  (1.0 - options_.infeasibility_margin) * theta, theta) ||
           AtMost(trial.objective,
                  current.objective - options_.objective_margin * theta,
                  current.objective);
  }

  bool IsAcceptable(const Measures& trial) const {
    for (const Measures& entry : entries_) {
      if (!AtMost(trial.infeasibility, entry.infeasibility,
                  entry.infeasibility) &&
          !AtMost(trial.objective, entry.objective, entry.objective)) {
        return false;
      }
    }
    return std::isfinite(trial.objective);
  }

  // Entries include the margins.
  void Add(const Measures& current) {
    const double theta = current.infeasibility;
    const Measures entry{
        .objective = current.objective - options_.objective_margin * theta,
        .infeasibility = (1.0 - options_.infeasibility_margin) * theta};
    std::erase_if(entries_, [&entry](const Measures& old) {
      return old.objective >= entry.objective &&
             old.infeasibility >= entry.infeasibility;
    });
    entries_.push_back(entry);
  }

  Filter options_;
  std::vector<Measures> entries_;
  double largest_ = kInfinity;  // No step may exceed this theta.
  double small_ = 0.0;          // Above this, theta has to come down first.
};

}  // namespace

std::unique_ptr<StepAcceptance> MakeFilter(const Filter& options) {
  return std::make_unique<FilterAcceptance>(options);
}

}  // namespace slop
