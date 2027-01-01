#include "slop/problem/loss.h"

#include <cmath>
#include <memory>

#include "gtest/gtest.h"

namespace slop {
namespace {

class Doubled final : public LossFunction {
 public:
  LossValue Evaluate(double s) const override { return {2.0 * s, 2.0, 0.0}; }
};

TEST(LossTest, DerivativesMatchFiniteDifferences) {
  for (const Loss& loss :
       {Loss(LeastSquares{}), Loss(Huber{.delta = 0.7}),
        Loss(Cauchy{.delta = 1.3}), Loss(Tukey{.delta = 2.0}),
        Loss(CustomLoss{.function = std::make_shared<Doubled>()})}) {
    for (double s : {0.1, 0.4, 1.0, 3.0, 5.0}) {
      const double h = 1e-5;
      const LossValue at = EvaluateLoss(loss, s);
      const LossValue plus = EvaluateLoss(loss, s + h);
      const LossValue minus = EvaluateLoss(loss, s - h);
      EXPECT_NEAR(at.first, (plus.value - minus.value) / (2 * h), 1e-8);
      EXPECT_NEAR(at.second, (plus.first - minus.first) / (2 * h), 1e-8);
    }
    EXPECT_EQ(EvaluateLoss(loss, 0.0).value, 0.0);
  }
}

// An infinite residual is undefined, although Tukey's loss is constant far out.
TEST(LossTest, TukeyAtItsLimits) {
  EXPECT_EQ(EvaluateLoss(Tukey{}, INFINITY).value, INFINITY);
  for (const double delta : {1e3, 1e7, 1e9}) {
    EXPECT_NEAR(EvaluateLoss(Tukey{.delta = delta}, 1.0).value, 1.0, 2e-6);
  }
}

TEST(LossTest, Weight) {
  EXPECT_EQ(Weight(Huber{.delta = 1.0, .weight = 3.0}), 3.0);
}

}  // namespace
}  // namespace slop
