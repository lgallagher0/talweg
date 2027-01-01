#include "slop/algorithms/ddp/box.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "slop/core/allocation_test_util.h"
#include "slop/core/random_test_util.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/stage_builder.h"
#include "slop/riccati/riccati.h"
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

// Three inputs. The sum residual couples all inputs.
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

// min |u - c|^2 / 2 + rho (sum(u) - t)^2 / 2 over a box has u = c - y, clipped,
// where y = rho (sum(u) - t). The stage is convex, so it needs no shift,
// however stiff the sum is.
TEST(BoxDdp, StiffSumOfInputs) {
  std::mt19937 random = SeededRandom(1);
  for (const int m : {2, 3, 5, 8, 12}) {
    for (const double rho : {1., 1e4, 1e8}) {
      for (int trial = 0; trial < 10; ++trial) {
        SCOPED_TRACE(testing::Message()
                     << m << " inputs, rho " << rho << ", trial " << trial);
        Eigen::VectorXd c(m);
        for (double& v : c) v = UniformReal(-0.5, 1.5)(random);
        const double t = UniformReal(0.2, 0.9)(random) * m;
        double low = -1e9, high = 1e9;
        const auto inputs = [&](double y) {
          return (c.array() - y).cwiseMax(0.).cwiseMin(1.).matrix().eval();
        };
        for (int i = 0; i < 200; ++i) {
          const double y = 0.5 * (low + high);
          (y < rho * (inputs(y).sum() - t) ? low : high) = y;
        }
        StageBuilder stage(Euclidean(1), m);
        stage.AddResidual("near", Autodiff(m, [=](auto&&, auto&& u, auto&& r) {
                            for (int i = 0; i < m; ++i) r[i] = u[i] - c[i];
                          }));
        stage.AddResidual("sum",
                          Autodiff(1,
                                   [=](auto&&, auto&& u, auto&& r) {
                                     r[0] = u[0] - t;
                                     for (int i = 1; i < m; ++i) r[0] += u[i];
                                   }),
                          LeastSquares{.weight = rho});
        stage.SetControlBounds({.lower = 0., .upper = 1.});
        OcpProblem p(Eigen::VectorXd::Zero(1));
        p.AddStages(*stage.Build(), 1);
        auto solver = Solver::Create(std::move(p), Box()).value();
        auto guess = solver.MakeTrajectory();
        guess.control(0).setConstant(t / m);
        const auto result = solver.Solve(guess);
        EXPECT_EQ(result.status, SolveStatus::kConverged);
        EXPECT_EQ(result.stats.max_regularization, 0.);
        EXPECT_LE(result.stats.iterations, 3);
        EXPECT_LT((result.solution.control(0) - inputs(low)).norm(), 1e-6);
      }
    }
  }
}

// Without active bounds this is a Riccati recursion. Two unstable states over
// many stages: roundoff that is not symmetric in the cost to go would double
// with every stage.
TEST(BoxDdp, UnstableDynamics) {
  OcpLayout layout;
  layout.num_initial_rows = 2;
  for (int k = 0; k <= 60; ++k) {
    layout.stages.push_back({.num_states = 2, .num_controls = k < 60 ? 2 : 0});
  }
  const auto offsets = std::make_shared<const OcpOffsets>(layout);
  StoredMatrix hessian = StoredMatrix::OcpHessian(offsets);
  StoredMatrix jacobian = StoredMatrix::OcpJacobian(offsets);
  jacobian.initial().setIdentity();
  for (int k = 0; k <= 60; ++k) {
    hessian.stage(k).setIdentity();
    hessian.stage(k)(1, 0) = 0.3;
    if (k == 60) break;
    jacobian.stage(k) << 2.0, 0.3, 1.0, 0.1, 0.1, 2.0, 0.0, 1.0;
    jacobian.next_state(k) = -Eigen::MatrixXd::Identity(2, 2);
  }
  KktSystem system;
  system.hessian = &hessian;
  system.jacobian = &jacobian;
  system.Reset();
  Eigen::VectorXd rhs = Eigen::VectorXd::Zero(system.num_steps() + 122);
  rhs[system.num_steps()] = 1.0;

  ProblemInfo info;
  info.ocp = offsets;
  info.num_steps = system.num_steps();
  info.num_rows = system.num_rows();
  info.lower.setConstant(info.num_steps, -kInfinity);
  info.upper.setConstant(info.num_steps, kInfinity);
  info.row_scale.setOnes(info.num_rows);
  for (const StageOffsets& s : offsets->stages) {
    info.stage_points.push_back({.x = s.x, .nx = s.nx, .u = s.u, .nu = s.nu});
  }
  BoxSweep sweep(info);
  Eigen::VectorXd actual = rhs;
  ASSERT_TRUE(
      sweep.Solve(system, rhs, Eigen::VectorXd::Zero(info.num_steps), actual));

  auto riccati = MakeRiccati();
  ASSERT_TRUE(riccati->Analyze(system).ok());
  ASSERT_EQ(riccati->Factor(system).status, FactorStatus::kOk);
  Eigen::MatrixXd expected(rhs.size(), 1);
  ASSERT_TRUE(riccati->Solve(rhs, expected).accurate);
  EXPECT_LT((actual - expected).norm(), 1e-9 * expected.norm());
  for (size_t k = 0; k < 60; ++k) {
    EXPECT_LT((sweep.gains().state[k] - riccati->gains()->state[k]).norm(),
              1e-9);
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

// A cart goes from 0 to 1 and stops. The velocity at half time is given too.
// Both targets are equal state bounds, or rows.
TEST(BoxDdp, EqualBoundsOnLaterStates) {
  constexpr int kSteps = 10;
  constexpr double kLimit = 0.85;
  std::vector<SolveResult> results;
  for (bool rows : {false, true}) {
    const auto running = [] {
      StageBuilder stage(Euclidean(2), 1);
      stage.SetDynamics(Autodiff(2, [](auto&& x, auto&& u, auto&& y) {
        y[0] = x[0] + 0.25 * x[1];
        y[1] = x[1] + 0.25 * u[0];
      }));
      stage.SetControlBounds({.lower = -kLimit, .upper = kLimit});
      stage.AddResidual("effort", Autodiff(1, [](auto&&, auto&& u, auto&& y) {
                          y[0] = u[0];
                        }));
      return stage;
    };
    StageBuilder middle = running(), goal(Euclidean(2), 0);
    if (rows) {
      middle.AddConstraint(
          "speed",
          Autodiff(1, [](auto&& x, auto&&, auto&& y) { y[0] = x[1] - 0.9; }),
          Equal(0.));
      goal.AddConstraint("goal",
                         Autodiff(2,
                                  [](auto&& x, auto&&, auto&& y) {
                                    y[0] = x[0] - 1.;
                                    y[1] = x[1];
                                  }),
                         Equal(0.));
    } else {
      middle.SetStateBounds({.lower = Eigen::Vector2d(-kInfinity, 0.9),
                             .upper = Eigen::Vector2d(kInfinity, 0.9)});
      goal.SetStateBounds(Equal(Eigen::Vector2d(1., 0.)));
    }
    OcpProblem p(Eigen::VectorXd::Zero(2));
    p.AddStages(*running().Build(), kSteps / 2);
    p.AddStages(*middle.Build(), 1);
    p.AddStages(*running().Build(), kSteps / 2 - 1);
    p.AddStages(*goal.Build(), 1);
    auto solver = Solver::Create(std::move(p), Box());
    ASSERT_TRUE(solver.ok()) << solver.status();
    results.push_back(solver->Solve(solver->MakeTrajectory()));
    const SolveResult& result = results.back();
    ASSERT_EQ(result.status, SolveStatus::kConverged);
    double largest = 0.;
    for (int k = 0; k < kSteps; ++k) {
      largest = std::max(largest, std::abs(result.solution.control(k)[0]));
    }
    EXPECT_EQ(largest, kLimit);  // Active, and never beyond.
    EXPECT_NEAR(result.solution.state(kSteps / 2)[1], 0.9, 1e-5);
    EXPECT_NEAR(result.solution.state(kSteps)[0], 1., 1e-5);
    EXPECT_NEAR(result.solution.state(kSteps)[1], 0., 1e-5);
  }
  EXPECT_NEAR(results[0].objective, results[1].objective, 1e-4);
  EXPECT_TRUE(results[0].solution.x.isApprox(results[1].solution.x, 1e-4));
}

// A given first state ignores its bounds, also if it violates them. The
// waypoint of x = 1 on stage 1 gets there when the horizon moves on.
TEST(BoxDdp, WaypointReachesTheFirstState) {
  std::vector<SolveResult> results;
  for (const SolverConfig& config : {Box(), presets::Ddp()}) {
    const auto running = [](const Bounds& bounds) {
      StageBuilder stage(Euclidean(1), 1);
      stage.SetDynamics(Autodiff(
          1, [](auto&& x, auto&& u, auto&& y) { y[0] = x[0] + 0.5 * u[0]; }));
      stage.SetControlBounds({.lower = -3., .upper = 3.});
      stage.SetStateBounds(bounds);
      stage.AddResidual("cost", Autodiff(2, [](auto&& x, auto&& u, auto&& y) {
                          y[0] = x[0] - 4.;
                          y[1] = 0.1 * u[0];
                        }));
      return stage.Build();
    };
    StageBuilder goal(Euclidean(1), 0);
    OcpProblem p(Eigen::VectorXd::Zero(1));
    p.AddStages(*running({}), 1);
    p.AddStages(*running(Equal(1.)), 1);
    p.AddStages(*running({}), 3);
    p.AddStages(*goal.Build(), 1);
    auto solver = Solver::Create(std::move(p), config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    SolveResult result = solver->Solve(solver->MakeTrajectory());
    ASSERT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_NEAR(result.solution.state(1)[0], 1., 1e-5);

    const absl::Status shifted = solver->ShiftHorizon();
    ASSERT_TRUE(shifted.ok()) << shifted;
    ASSERT_TRUE(
        solver->SetInitialState(Eigen::VectorXd::Constant(1, 0.8)).ok());
    results.push_back(solver->Solve(solver->MakeTrajectory()));
    ASSERT_EQ(results.back().status, SolveStatus::kConverged);
    EXPECT_EQ(results.back().solution.state(0)[0], 0.8);
    EXPECT_LT(results.back().residuals.primal, 1e-6);
  }
  const SolveResult &box = results[0], &plain = results[1];
  EXPECT_TRUE(box.solution.x.isApprox(plain.solution.x, 1e-5));
  EXPECT_TRUE(box.solution.lambda.isApprox(plain.solution.lambda, 1e-4));
  ASSERT_EQ(box.gains.size(), plain.gains.size());
  ASSERT_FALSE(box.gains.empty());
  for (size_t k = 0; k < box.gains.size(); ++k) {
    EXPECT_LT((box.gains[k] - plain.gains[k]).norm(), 1e-3) << "stage " << k;
  }
}

TEST(BoxDdp, RejectBarrier) {
  auto config = Box();
  config.inequalities = Barrier{};
  EXPECT_FALSE(Solver::Create(Coupled(), config).ok());
}
}  // namespace
}  // namespace slop
