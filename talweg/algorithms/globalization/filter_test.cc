#include "talweg/algorithms/globalization/filter.h"

#include <cmath>
#include <memory>

#include "gtest/gtest.h"

namespace talweg {
namespace {

Measures At(double phi, double theta) {
  return {.objective = phi, .infeasibility = theta};
}

TEST(FilterTest, NeedsAnArmijoDecreaseWhenAlmostFeasible) {
  const auto filter = MakeFilter({});
  const Measures current = At(1.0, 1e-6);
  filter->Reset(current);
  const StepModel model{.linear = -1.0};
  EXPECT_TRUE(filter->Test(current, At(0.9, 1e-2), model, 1.0).accepted);
  // Falls, but by too little, although theta falls a lot.
  const Verdict verdict = filter->Test(current, At(1.0 - 1e-5, 0), model, 1.0);
  EXPECT_FALSE(verdict.accepted);
  EXPECT_EQ(verdict.reason, RejectReason::kInsufficientDecrease);
}

TEST(FilterTest, EitherMeasureMayImproveWhenInfeasible) {
  const auto filter = MakeFilter({});
  const Measures current = At(1.0, 2.0);
  filter->Reset(current);
  const StepModel model{.linear = -1.0};
  EXPECT_TRUE(filter->Test(current, At(50.0, 1.9), model, 1.0).accepted);
  EXPECT_TRUE(filter->Test(current, At(0.5, 3.0), model, 1.0).accepted);
  EXPECT_FALSE(filter->Test(current, At(1.0, 2.0), model, 1.0).accepted);
  EXPECT_FALSE(filter->Test(current, At(-1e9, 2.1e4), model, 1.0).accepted);
}

TEST(FilterTest, RemembersPointsItLeft) {
  const auto filter = MakeFilter({});
  const StepModel model{.linear = 1.0};
  const Measures first = At(1.0, 2.0);
  const Measures second = At(5.0, 1.0);
  filter->Reset(first);
  filter->Accept(first, second, model, 1.0);
  // Better than the second point, but not than the first.
  const Verdict verdict = filter->Test(second, At(1.5, 2.5), model, 1.0);
  EXPECT_FALSE(verdict.accepted);
  EXPECT_EQ(verdict.reason, RejectReason::kFilter);
  filter->Reset(second);
  EXPECT_TRUE(filter->Test(second, At(1.5, 2.5), model, 1.0).accepted);
}

TEST(FilterTest, ObjectiveStepsLeaveNoEntry) {
  const auto filter = MakeFilter({});
  const Measures first = At(1.0, 1e-6);
  filter->Reset(first);
  filter->Accept(first, At(0.0, 1e-3), {.linear = -1.0}, 1.0);
  EXPECT_TRUE(filter->AcceptsAfterRestoration(first, At(5.0, 1e-3)));
  filter->StartRestoration(At(1.0, 1e-3));
  EXPECT_FALSE(filter->AcceptsAfterRestoration(first, At(5.0, 1e-3)));
  EXPECT_TRUE(filter->AcceptsAfterRestoration(first, At(5.0, 0.9e-3)));
}

// Also where theta was too large to insist on Armijo's rule. An entry with a
// low theta would block the way back (CUTEst problem bt4).
TEST(FilterTest, ObjectiveStepsLeaveNoEntryAtAnyInfeasibility) {
  const auto filter = MakeFilter({});
  const Measures first = At(-18.6, 2.3e-4);
  const Measures second = At(-28591.0, 3315.0);
  const StepModel model{.linear = -1420.0};
  filter->Reset(first);
  filter->Accept(first, second, model, 0.5);
  EXPECT_TRUE(filter->Test(second, At(-12.0, 241.0), model, 1.0).accepted);
}

TEST(FilterTest, RejectsNanAndToleratesRoundoff) {
  const auto filter = MakeFilter({});
  const Measures current = At(1e6, 0.0);
  filter->Reset(current);
  const StepModel model{.linear = -1e-14};
  EXPECT_TRUE(filter->Test(current, At(1e6 + 1e-9, 0), model, 1).accepted);
  EXPECT_FALSE(filter->Test(current, At(1e6 + 1e-7, 0), model, 1).accepted);
  EXPECT_FALSE(filter->Test(current, At(NAN, 0), model, 1).accepted);
  EXPECT_FALSE(filter->Test(current, At(0, NAN), model, 1).accepted);
  EXPECT_FALSE(filter->Test(current, At(-INFINITY, 0), model, 1).accepted);
}

// Equation (23): below this length, no step can pass the tests.
TEST(FilterTest, StepsBelowTheMinimumCannotPass) {
  const auto filter = MakeFilter({});
  const Measures current = At(0.0, 1e-3);
  filter->Reset(current);
  const StepModel model{.linear = -1e-4};
  const double alpha = filter->MinStep(current, model);
  EXPECT_GT(alpha, 0.0);
  // The linear model of both measures.
  const Measures trial = At(alpha * model.linear, (1.0 - alpha) * 1e-3);
  EXPECT_FALSE(filter->Test(current, trial, model, alpha).accepted);
  EXPECT_EQ(filter->MinStep(At(0.0, 0.0), model), 0.0);
}

}  // namespace
}  // namespace talweg
