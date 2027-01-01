#include "gtest/gtest.h"
#include "slop/core/allocation_test_util.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/stage_builder.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace slop {
namespace {
SolverConfig Box() {
  auto config = presets::Ddp();
  config.step = NonlinearRollout{.box_controls = true};
  return config;
}

// H = [2 1; 1 2]. Clipping the unconstrained solution (2,0) fails:
// fixing u0 at 1 makes the optimal u1 equal to 0.5.
OcpProblem Coupled(bool mixed = false) {
  auto residual = [](auto&& x, auto&& u, auto&& r) {
    r[0] = u[0] - 2.;
    r[1] = u[1] + x[0];
    r[2] = u[0] + u[1] - 2.;
  };
  StageBuilder stage(Euclidean(1), 2);
  stage.AddResidual("coupled", Autodiff(3, residual));
  stage.SetControlBounds({.upper = Eigen::Vector2d(1., kInfinity)});
  if (mixed)
    stage.AddConstraint(
        "path",
        Autodiff(1, [](auto&& x, auto&& u, auto&& y) { y[0] = x[0] + u[1]; }),
        {.upper = 0.25});
  OcpProblem p(Eigen::VectorXd::Zero(1));
  p.AddStages(*stage.Build(), 1);
  return p;
}

TEST(BoxDdp, CoupledAndWarmStart) {
  auto solver = Solver::Create(Coupled(), Box()).value();
  auto guess = solver.MakeTrajectory();
  auto result = solver.Solve(guess);
  ASSERT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.control(0)[0], 1., 1e-10);
  EXPECT_NEAR(result.solution.control(0)[1], 0.5, 1e-10);
  EXPECT_NEAR(result.solution.control_bound_multipliers(0)[0], 1.5, 1e-9);
  ASSERT_EQ(result.gains.size(), 1);
  EXPECT_NEAR(result.gains[0](0, 0), 0., 1e-10);
  EXPECT_NEAR(result.gains[0](1, 0), -0.5, 1e-10);
  AllowEigenAllocation(false);
  solver.Solve(guess, &result);
  AllowEigenAllocation(true);
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  ASSERT_TRUE(solver.SetInitialState(Eigen::VectorXd::Constant(1, -4.)).ok());
  solver.Solve(result.solution, &result);
  ASSERT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.control(0)[0], 2. / 3., 1e-8);
  EXPECT_NEAR(result.solution.control_bound_multipliers(0)[0], 0., 1e-9);
}

TEST(BoxDdp, ProjectBeforeFirstIteration) {
  auto config = Box();
  config.max_iterations = 0;
  auto solver = Solver::Create(Coupled(), config).value();
  auto guess = solver.MakeTrajectory();
  guess.control(0)[0] = 5.;
  auto result = solver.Solve(guess);
  EXPECT_EQ(result.status, SolveStatus::kMaxIterations);
  EXPECT_EQ(result.solution.control(0)[0], 1.);
}

TEST(BoxDdp, MixWithAugmentedLagrangian) {
  auto solver = Solver::Create(Coupled(true), Box()).value();
  auto result = solver.Solve(solver.MakeTrajectory());
  ASSERT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.control(0)[0], 1., 1e-8);
  EXPECT_NEAR(result.solution.control(0)[1], 0.25, 1e-6);
  EXPECT_NEAR(result.solution.constraint_multipliers(0)[0], 0.5, 1e-5);
}

// The projected Newton branch. The sum residual couples all inputs.
// At (1, 0.5, -1) the residual of the sum is -0.5, so the only
// free coordinate is stationary and the other two point out of the box.
TEST(BoxDdp, ThreeInputsAndFixedCoordinate) {
  for (bool fixed : {false, true}) {
    StageBuilder stage(Euclidean(1), 3);
    stage.AddResidual("coupled", Autodiff(4, [](auto&&, auto&& u, auto&& r) {
                        r[0] = u[0] - 4.;
                        r[1] = u[1];
                        r[2] = u[2] + 3.;
                        r[3] = u[0] + u[1] + u[2] - 1.;
                      }));
    Eigen::Vector3d lower(-1., -1., -1.);
    if (fixed) lower[0] = 1.;
    stage.SetControlBounds({.lower = lower, .upper = 1.});
    OcpProblem p(Eigen::VectorXd::Zero(1));
    p.AddStages(*stage.Build(), 1);
    auto solver = Solver::Create(std::move(p), Box()).value();
    auto guess = solver.MakeTrajectory();
    auto result = solver.Solve(guess);
    ASSERT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_TRUE(result.solution.control(0).isApprox(
        Eigen::Vector3d(1., 0.5, -1.), 1e-8));
    EXPECT_TRUE(result.solution.control_bound_multipliers(0).isApprox(
        Eigen::Vector3d(3.5, 0., -1.5), 1e-8));
    AllowEigenAllocation(false);
    solver.Solve(guess, &result);
    AllowEigenAllocation(true);
    EXPECT_EQ(result.status, SolveStatus::kConverged);
  }
}

TEST(BoxDdp, ScalarRolloutAndGaps) {
  StageBuilder run(Euclidean(1), 1), end(Euclidean(1), 0);
  run.SetDynamics(
      Autodiff(1, [](auto&& x, auto&& u, auto&& y) { y[0] = x[0] + u[0]; }));
  run.SetControlBounds({.lower = -1., .upper = 1.});
  run.AddResidual("effort",
                  Autodiff(1, [](auto&&, auto&& u, auto&& y) { y[0] = u[0]; }));
  end.AddResidual("terminal", Autodiff(1, [](auto&& x, auto&&, auto&& y) {
                    y[0] = x[0] - 9.;
                  }));
  OcpProblem p(Eigen::VectorXd::Constant(1, 1.));
  p.AddStages(*run.Build(), 4);
  p.AddStages(*end.Build(), 1);
  for (bool gradual : {false, true}) {
    auto config = Box();
    config.step =
        NonlinearRollout{.close_gaps_gradually = gradual, .box_controls = true};
    auto solver = Solver::Create(p.Clone(), config).value();
    auto result = solver.Solve(solver.MakeTrajectory());
    ASSERT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_NEAR(result.objective, 10., 1e-8);
    for (int k = 0; k < 4; ++k) {
      EXPECT_EQ(result.solution.control(k)[0], 1.);
      EXPECT_NEAR(result.solution.control_bound_multipliers(k)[0], 3., 1e-8);
    }
  }
}

TEST(BoxDdp, RejectBarrier) {
  auto config = Box();
  config.inequalities = Barrier{};
  EXPECT_FALSE(Solver::Create(Coupled(), config).ok());
}
}  // namespace
}  // namespace slop
