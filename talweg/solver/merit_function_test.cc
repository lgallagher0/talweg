#include <memory>

#include "gtest/gtest.h"
#include "talweg/solver/newton.h"
#include "talweg/solver/strategies.h"

namespace talweg {
namespace {

// Exact rows are met up to roundoff, which may not raise the weight.
TEST(MeritFunctionTest, RoundoffInExactRowsDoesNotRaiseTheWeight) {
  const std::unique_ptr<StepAcceptance> merit = MakeMeritFunction({});
  const Measures current{.objective = -0.76, .infeasibility = 3.8e-15};
  const Measures worse{.objective = 8.3, .infeasibility = 2.4e-15};
  StepModel model;
  model.linear = -0.53;
  model.quadratic = 19.1;
  model.infeasibility = 0.0;
  merit->Reset(current);
  merit->StartStep(current, model);
  EXPECT_LE(merit->nu(), 10.0);
  EXPECT_FALSE(merit->Test(current, worse, model, 1.0).accepted);
}

// A violation that matters still does.
TEST(MeritFunctionTest, RealViolationsRaiseTheWeight) {
  const std::unique_ptr<StepAcceptance> merit = MakeMeritFunction({});
  const Measures current{.objective = 0.0, .infeasibility = 1e-3};
  StepModel model;
  model.linear = 1.0;
  model.infeasibility = 0.0;
  merit->Reset(current);
  merit->StartStep(current, model);
  EXPECT_GT(merit->nu(), 1e3);
}

// Where the objective falls faster than any weight can punish, only the cap
// keeps an iterate from running away.
TEST(MeritFunctionTest, HugeViolationsAreRejected) {
  const std::unique_ptr<StepAcceptance> merit = MakeMeritFunction({});
  const Measures current{.objective = 5.0, .infeasibility = 1.2};
  const Measures away{.objective = -1e17, .infeasibility = 6e8};
  StepModel model;
  model.linear = 0.1;
  model.infeasibility = 0.0;
  merit->Reset(current);
  merit->StartStep(current, model);
  EXPECT_FALSE(merit->Test(current, away, model, 1.0).accepted);
}

}  // namespace
}  // namespace talweg
