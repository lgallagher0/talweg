#include "talweg/solver/infeasibility.h"

#include "gtest/gtest.h"
#include "talweg/problem/autodiff.h"
#include "talweg/problem/nlp_builder.h"
#include "talweg/solver/config_test_util.h"
#include "talweg/solver/presets.h"
#include "talweg/solver/solver.h"

namespace talweg {
namespace {

// At x_0 = 0 the violation of x_0^2 = 1 is stationary, but a maximum.
TEST(VerdictTest, AMaximumOfTheViolationProvesNothing) {
  for (const SolverConfig& config :
       {presets::InteriorPoint(), PenalizedInteriorPoint(),
        presets::ProximalAl(), presets::LevenbergMarquardt(),
        presets::FilterSqp(), presets::FunnelSqp()}) {
    NlpBuilder builder;
    const BlockId x = builder.AddVariables(2);
    builder.AddResidual(
        "pull", Autodiff(1, [](auto&& x, auto&& out) { out[0] = x[1] - 1.0; }),
        LeastSquares{}, {x});
    builder.AddConstraint(
        "square",
        Autodiff(1, [](auto&& x, auto&& out) { out[0] = x[0] * x[0]; }),
        Equal(1.0), {x});
    auto solver = Solver::Create(builder.Build(), config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    EXPECT_NE(solver->Solve(Eigen::Vector2d(0.0, 0.0)).status,
              SolveStatus::kLocallyInfeasible)
        << ToText(config);
  }
}

}  // namespace
}  // namespace talweg
