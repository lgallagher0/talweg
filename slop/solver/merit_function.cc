// The merit function phi + nu * theta.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

#include "slop/solver/newton.h"

namespace slop {
namespace {

class MeritAcceptance final : public StepAcceptance {
 public:
  explicit MeritAcceptance(const MeritFunction& options) : options_(options) {}

  void Reset(const Measures& current) override {
    nu_ = kInitialWeight;
    largest_ =
        options_.max_infeasibility * std::max(1.0, current.infeasibility);
  }

  // The smallest nu for which the model predicts that the merit function falls
  // by kInfeasibilityShare * nu * theta. Following the prediction instead of
  // the multipliers keeps one bad estimate from inflating nu for good. A
  // predicted reduction of theta that is only roundoff does not count: dividing
  // by it would make nu so large that any objective is accepted.
  void StartStep(const Measures& current, const StepModel& model) override {
    const double reduction = current.infeasibility - model.infeasibility;
    const double increase = model.linear + 0.5 * std::max(0.0, model.quadratic);
    if (reduction <= kNegligibleInfeasibility || increase <= Roundoff(current))
      return;
    nu_ = std::max(nu_, increase / ((1.0 - kInfeasibilityShare) * reduction));
  }

  Verdict Test(const Measures& current, const Measures& trial,
               const StepModel& model, double alpha) const override {
    const double reduction = current.infeasibility - model.infeasibility;
    const double slope = std::min(0.0, model.linear - nu_ * reduction);
    Verdict verdict;
    verdict.actual = Merit(current) - Merit(trial);
    verdict.predicted = model.Decrease(alpha) + alpha * nu_ * reduction;
    verdict.accepted = trial.infeasibility <= largest_ &&
                       Merit(trial) <= Merit(current) +
                                           options_.armijo * alpha * slope +
                                           Roundoff(current);
    if (!verdict.accepted) {
      verdict.reason = RejectReason::kInsufficientDecrease;
    }
    return verdict;
  }

  double nu() const override { return nu_; }

 private:
  // Far below 1, an early step can trade a huge violation for a lower
  // objective, and take dozens of iterations to come back.
  static constexpr double kInitialWeight = 1.0;
  static constexpr double kInfeasibilityShare = 0.1;

  double Merit(const Measures& m) const {
    return m.objective + nu_ * m.infeasibility;
  }
  // What a merit value may be off by, so that steps near a solution pass.
  double Roundoff(const Measures& m) const {
    return 10.0 * std::numeric_limits<double>::epsilon() *
           (1.0 + std::abs(m.objective) + nu_ * m.infeasibility);
  }

  MeritFunction options_;
  double nu_ = kInitialWeight;
  double largest_ = kInfinity;  // No step may exceed this theta.
};

}  // namespace

std::unique_ptr<StepAcceptance> MakeMeritFunction(
    const MeritFunction& options) {
  return std::make_unique<MeritAcceptance>(options);
}

}  // namespace slop
