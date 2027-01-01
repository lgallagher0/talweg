#include "slop/solver/infeasibility.h"

#include <optional>

#include "gtest/gtest.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/nlp_builder.h"
#include "slop/problem/stage_builder.h"
#include "slop/solver/config_test_util.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace slop {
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

// x_1 = x_0 + u_0 with x_0 = 0 and |u_0| <= 1, and a last state to be added.
OcpProblem Move(const StageBuilder& last) {
  StageBuilder move(Euclidean(1), 1);
  move.SetDynamics(Autodiff(
      1, [](auto&& x, auto&& u, auto&& next) { next[0] = x[0] + u[0]; }));
  move.AddResidual("effort", Autodiff(1, [](auto&&, auto&& u, auto&& out) {
                     out[0] = u[0];
                   }));
  move.SetControlBounds({.lower = -1.0, .upper = 1.0});
  OcpProblem problem(Eigen::VectorXd::Zero(1));
  problem.AddStages(*move.Build(), 1);
  problem.AddStages(*last.Build(), 1);
  return problem;
}

void AddGoal(const Bounds& bounds, std::optional<Penalty> soft,
             StageBuilder* last) {
  last->AddConstraint(
      "goal",
      Autodiff(1, [](auto&& x, auto&&, auto&& out) { out[0] = 1.0 * x[0]; }),
      bounds, soft);
}

// Equal bounds hold x_1 at 0, and the row x_1 >= 1 depends on nothing else. If
// it is hard, the start already shows that no step can help.
TEST(VerdictTest, ARowOfFixedVariablesIsSettledAtTheStart) {
  for (const SolverConfig& config :
       {presets::InteriorPoint(), presets::FilterSqp(), presets::FunnelSqp(),
        presets::ProximalAl(), presets::LevenbergMarquardt()}) {
    for (const bool soft : {false, true}) {
      StageBuilder last(Euclidean(1), 0);
      last.SetStateBounds(Equal(0.0));
      AddGoal({.lower = 1.0},
              soft ? std::optional<Penalty>(L1Penalty{}) : std::nullopt, &last);
      auto solver = Solver::Create(Move(last), config);
      ASSERT_TRUE(solver.ok()) << solver.status();
      const SolveResult result = solver->Solve(solver->MakeTrajectory());
      if (soft) {
        EXPECT_EQ(result.status, SolveStatus::kConverged) << ToText(config);
        continue;
      }
      EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible)
          << ToText(config);
      EXPECT_EQ(result.message,
                "stage 1, constraint goal, row 0 is 0, out of its bounds, and "
                "depends only on variables that equal bounds hold");
      EXPECT_EQ(result.stats.iterations, 0);
    }
  }
}

// The goal is out of reach, which these methods confirm by another solve from
// the guess. An Nlp with an OcpLayout takes the same path as an OcpProblem.
TEST(VerdictTest, AnNlpWithStagesIsInfeasibleToo) {
  for (const SolverConfig& config :
       {presets::LevenbergMarquardt(), presets::ProximalAl()}) {
    StageBuilder last(Euclidean(1), 0);
    AddGoal(Equal(5.0), std::nullopt, &last);
    auto solver = Solver::Create(AsNlp(Move(last)), config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    EXPECT_EQ(solver->Solve(solver->MakeTrajectory()).status,
              SolveStatus::kLocallyInfeasible);
  }
}

}  // namespace
}  // namespace slop
