// The funnel of Kiessling, Leyffer and Vanaret (2024): instead of a filter, one
// bound on the infeasibility, which only shrinks.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

#include "talweg/algorithms/sqp/sqp.h"

namespace talweg {
namespace {

class FunnelAcceptance final : public StepAcceptance {
 public:
  explicit FunnelAcceptance(const Funnel& options) : options_(options) {}

  void Reset(const Measures& current) override {
    width_ =
        std::max(kMinInitialWidth, kInitialWidthFactor * current.infeasibility);
  }

  Verdict Test(const Measures& current, const Measures& trial,
               const StepModel& model, double alpha) const override {
    Verdict verdict;
    verdict.predicted = model.Decrease(alpha);
    verdict.actual = current.objective - trial.objective;
    // Written so that NaN is rejected.
    if (!(trial.infeasibility <= width_) || !std::isfinite(trial.objective)) {
      verdict.reason = RejectReason::kFilter;
      return verdict;
    }
    verdict.accepted = IsObjectiveStep(current, model, alpha)
                           ? HasArmijoDecrease(current, trial, model, alpha)
                           : trial.infeasibility <= options_.margin * width_;
    if (!verdict.accepted) verdict.reason = RejectReason::kInsufficientDecrease;
    return verdict;
  }

  void Accept(const Measures& current, const Measures& trial,
              const StepModel& model, double alpha) override {
    if (IsObjectiveStep(current, model, alpha)) return;
    width_ = (1.0 - options_.shrink) * trial.infeasibility +
             options_.shrink * width_;
  }

  // Restoration has to end inside a funnel that is as wide as its start.
  void StartRestoration(const Measures& current) override {
    width_ = std::min(width_, current.infeasibility);
  }
  bool AcceptsAfterRestoration(const Measures& /*current*/,
                               const Measures& trial) const override {
    return trial.infeasibility <= options_.margin * width_ &&
           std::isfinite(trial.objective);
  }

 private:
  bool IsObjectiveStep(const Measures& current, const StepModel& model,
                       double alpha) const {
    return model.linear < 0.0 &&
           -alpha * model.linear > options_.switching_factor *
                                       current.infeasibility *
                                       current.infeasibility;
  }

  // Up to roundoff in the objective.
  bool HasArmijoDecrease(const Measures& current, const Measures& trial,
                         const StepModel& model, double alpha) const {
    const double noise = 10.0 * std::numeric_limits<double>::epsilon() *
                         std::max(1.0, std::abs(current.objective));
    return trial.objective <=
           current.objective + options_.armijo * alpha * model.linear + noise;
  }

  static constexpr double kMinInitialWidth = 1.0;
  static constexpr double kInitialWidthFactor = 1.25;

  Funnel options_;
  double width_ = kInfinity;
};

}  // namespace

std::unique_ptr<StepAcceptance> MakeFunnel(const Funnel& options) {
  return std::make_unique<FunnelAcceptance>(options);
}

}  // namespace talweg
