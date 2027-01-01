// What a controller needs from a solver besides solutions: feedback gains,
// limits that hold, and a control whatever happens.

#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/stage_builder.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace slop {
namespace {

using Clock = std::chrono::steady_clock;

struct Options {
  double max_force = 5.0;
  std::function<void()> on_dynamics;  // Called by every evaluation of dynamics.
};

// A pendulum that swings to the top.
OcpProblem Pendulum(const Eigen::Vector2d& state, const Options& options = {}) {
  OcpProblem problem(state);
  constexpr int kHorizon = 20;
  for (int k = 0; k <= kHorizon; ++k) {
    const bool last = k == kHorizon;
    StageBuilder builder(Euclidean(2), last ? 0 : 1);
    if (!last) {
      builder.SetDynamics(Autodiff(
          2, [call = options.on_dynamics](auto&& x, auto&& u, auto&& next) {
            using std::sin;
            if (call) call();
            next[0] = x[0] + 0.05 * x[1];
            next[1] = x[1] + 0.05 * (9.81 * sin(x[0]) + u[0]);
          }));
      builder.SetControlBounds(
          {.lower = -options.max_force, .upper = options.max_force});
      builder.AddResidual("effort", Autodiff(1, [](auto&&, auto&& u, auto&& r) {
                            r[0] = 0.1 * u[0];
                          }));
    }
    const double weight = last ? 10.0 : 1.0;
    builder.AddResidual("top",
                        Autodiff(2, [weight](auto&& x, auto&&, auto&& r) {
                          r[0] = weight * x[0];
                          r[1] = 0.1 * weight * x[1];
                        }));
    problem.AddStage(builder.Build());
  }
  return problem;
}

Solver MakeSolver(OcpProblem problem, const SolverConfig& config) {
  absl::StatusOr<Solver> solver = Solver::Create(std::move(problem), config);
  EXPECT_TRUE(solver.ok()) << solver.status();
  return *std::move(solver);
}

// Ends with a QP, so that gains take a factorization of their own.
SolverConfig SqpByStages() {
  SolverConfig config = presets::FilterSqp();
  config.subproblem = QpSolver{.backend = QpBackendType::kInterior};
  return config;
}

using Preset = SolverConfig (*)();
class ControlLoopTest : public testing::TestWithParam<Preset> {};

TEST_P(ControlLoopTest, GainsAreTheDerivativeOfTheControl) {
  SolverConfig config = GetParam()();
  config.tolerances.dual = config.tolerances.primal = 1e-9;
  config.tolerances.complementarity = 1e-9;
  const Eigen::Vector2d start(0.1, 0.0);
  const Trajectory guess = Pendulum(start).MakeTrajectory();
  Solver solver = MakeSolver(Pendulum(start), config);
  SolveResult result = solver.Solve(guess);
  ASSERT_EQ(result.status, SolveStatus::kConverged);

  Eigen::RowVector2d expected;
  constexpr double kDelta = 1e-4;
  for (int i = 0; i < 2; ++i) {
    double u[2];
    for (const int side : {0, 1}) {
      Eigen::Vector2d moved = start;
      moved[i] += side == 0 ? -kDelta : kDelta;
      ASSERT_TRUE(solver.SetInitialState(moved).ok());
      const SolveResult near = solver.Solve(result.solution);
      ASSERT_EQ(near.status, SolveStatus::kConverged);
      u[side] = near.solution.control(0)[0];
    }
    expected[i] = (u[1] - u[0]) / (2.0 * kDelta);
  }
  ASSERT_EQ(result.gains.size(), 21);
  EXPECT_TRUE(result.gains[0].isApprox(expected, 1e-2))
      << result.gains[0] << " but " << expected;

  // A start at the solution takes no step, and still has gains. The new solver
  // has nothing to remember them from.
  Solver fresh = MakeSolver(Pendulum(start), config);
  result = fresh.Solve(result.solution);
  ASSERT_EQ(result.status, SolveStatus::kConverged);
  ASSERT_EQ(result.stats.iterations, 0);
  ASSERT_EQ(result.gains.size(), 21);
  EXPECT_TRUE(result.gains[0].isApprox(expected, 1e-2))
      << result.gains[0] << " but " << expected;
}

// Another solve would show it if the gains left something behind.
TEST_P(ControlLoopTest, SolutionsDoNotDependOnGains) {
  const Eigen::Vector2d start(0.1, 0.0);
  SolverConfig config = GetParam()();
  Solver with = MakeSolver(Pendulum(start), config);
  config.feedback_gains = false;
  Solver without = MakeSolver(Pendulum(start), config);
  Trajectory guess = Pendulum(start).MakeTrajectory();
  for (int solve = 0; solve < 2; ++solve) {
    const SolveResult a = with.Solve(guess);
    const SolveResult b = without.Solve(guess);
    ASSERT_EQ(a.status, SolveStatus::kConverged);
    EXPECT_EQ(b.status, a.status);
    EXPECT_EQ(b.stats.iterations, a.stats.iterations);
    EXPECT_EQ(b.solution.x, a.solution.x);
    EXPECT_EQ(b.solution.lambda, a.solution.lambda);
    EXPECT_EQ(b.solution.z, a.solution.z);
    EXPECT_EQ(a.gains.size(), 21);
    EXPECT_TRUE(b.gains.empty());
    Eigen::VectorXd control(1);
    const Eigen::Vector2d measured = start + Eigen::Vector2d(0.01, 0.0);
    ASSERT_TRUE(without.Feedback(b, 0, measured, control).ok());
    EXPECT_NEAR(control[0], b.solution.control(0)[0], 1e-6);
    guess.x.array() += 0.01;
  }
}

// Counts evaluations and not time, which other programs can stretch.
TEST_P(ControlLoopTest, StopsNearTheTimeLimit) {
  SolverConfig config = GetParam()();
  config.max_seconds = 0.1;
  // Never good enough in that time. Later, all errors can be exactly 0.
  config.tolerances = {.primal = 1e-300, .dual = 1e-300};
  int in_time = 0;
  int late = 0;
  Clock::time_point limit;
  const Options slow{.on_dynamics = [&] {
    // The solver's limit is earlier: its clock started before the first call.
    if (in_time == 0) limit = Clock::now() + std::chrono::milliseconds(100);
    ++(Clock::now() < limit ? in_time : late);
    std::this_thread::sleep_for(std::chrono::microseconds(300));
  }};
  const Eigen::Vector2d start(1.0, 0.0);
  const Trajectory guess = Pendulum(start).MakeTrajectory();
  Solver solver = MakeSolver(Pendulum(start, slow), config);
  const SolveResult result = solver.Solve(guess);
  EXPECT_NE(result.status, SolveStatus::kConverged);
  // An iteration takes 60 to 100 calls, more with a longer line search.
  EXPECT_LE(late, 200);
  if (in_time > 200) EXPECT_GT(result.stats.iterations, 0);
}

TEST_P(ControlLoopTest, FeedbackIsCloseToANewSolve) {
  const Eigen::Vector2d start(0.1, 0.0);
  Solver solver = MakeSolver(Pendulum(start), GetParam()());
  const SolveResult result = solver.Solve(Pendulum(start).MakeTrajectory());
  ASSERT_EQ(result.status, SolveStatus::kConverged);
  const Eigen::Vector2d moved = start + Eigen::Vector2d(0.01, -0.02);
  Eigen::VectorXd control(1);
  ASSERT_TRUE(solver.Feedback(result, 0, moved, control).ok());
  ASSERT_TRUE(solver.SetInitialState(moved).ok());
  const double exact = solver.Solve(result.solution).solution.control(0)[0];
  const double planned = result.solution.control(0)[0];
  EXPECT_LT(std::abs(control[0] - exact), 0.1 * std::abs(planned - exact));

  // Far away, the bounds hold.
  ASSERT_TRUE(
      solver.Feedback(result, 0, Eigen::Vector2d(-3.0, 0.0), control).ok());
  EXPECT_EQ(control[0], 5.0);
  EXPECT_FALSE(
      solver.Feedback(result, 0, Eigen::Vector3d::Zero(), control).ok());
}

// However few iterations there are, a loop gets controls inside the bounds and
// a status that does not claim more than was reached.
TEST_P(ControlLoopTest, AFewIterationsPerSampleKeepItUp) {
  // Where the force can still hold the pendulum: 9.81 * sin(0.3) < 5.
  const Eigen::Vector2d start(0.3, 0.0);
  Solver solver = MakeSolver(Pendulum(start), GetParam()());
  const SolveResult first = solver.Solve(Pendulum(start).MakeTrajectory());
  ASSERT_EQ(first.status, SolveStatus::kConverged);
  for (const int iterations : {0, 1, 2}) {
    ASSERT_TRUE(solver.SetLimits(iterations).ok());
    Eigen::Vector2d state = start;
    SolveResult result = first;
    for (int i = 0; i < 100; ++i) {
      ASSERT_TRUE(solver.SetInitialState(state).ok());
      solver.Solve(result.solution, &result);
      EXPECT_LE(result.stats.iterations, iterations);
      if (result.status == SolveStatus::kConverged) {
        EXPECT_LE(result.residuals.primal, 1e-6);
      } else {
        EXPECT_TRUE(result.status == SolveStatus::kMaxIterations ||
                    result.status == SolveStatus::kAcceptable)
            << ToString(result.status);
      }
      Eigen::VectorXd control(1);
      ASSERT_TRUE(solver.Feedback(result, 0, state, control).ok());
      ASSERT_LE(std::abs(control[0]), 5.0);
      const double push = i % 10 == 0 ? 0.1 : 0.0;
      state = Eigen::Vector2d(
          state[0] + 0.05 * state[1],
          state[1] + 0.05 * (9.81 * std::sin(state[0]) + control[0]) + push);
      result.solution.ShiftHorizon();
    }
    if (iterations > 0) EXPECT_LT(std::abs(state[0]), 0.1) << iterations;
  }
}

// x+ = x + u over two steps at cost u^2 / 2 each, from `start`.
struct TwoSteps {
  double start = -1.0;
  // The first control's upper limit, by a bound or a row.
  double limit = kInfinity;
  bool limit_by_row = false;
  // Where the last state must lie, by bounds or a row.
  double goal_lower = 0.0;
  double goal_upper = 0.0;
  bool goal_by_bounds = false;
  std::optional<Penalty> soft;
  double cost = 1.0;

  OcpProblem Build() const {
    OcpProblem problem(Eigen::VectorXd::Constant(1, start));
    for (int k = 0; k < 2; ++k) {
      StageBuilder stage(Euclidean(1), 1);
      stage.SetDynamics(Autodiff(
          1, [](auto&& x, auto&& u, auto&& next) { next[0] = x[0] + u[0]; }));
      const auto control =
          Autodiff(1, [](auto&&, auto&& u, auto&& out) { out[0] = u[0]; });
      stage.AddResidual("effort", control, LeastSquares{.weight = cost});
      if (k == 0 && limit_by_row) {
        stage.AddConstraint("limit", control, {.upper = limit});
      } else if (k == 0) {
        stage.SetControlBounds({.upper = limit});
      }
      problem.AddStage(stage.Build());
    }
    StageBuilder last(Euclidean(1), 0);
    const Bounds goal{.lower = goal_lower, .upper = goal_upper};
    if (goal_by_bounds) {
      last.SetStateBounds(goal);
    } else {
      last.AddConstraint(
          "goal",
          Autodiff(1, [](auto&& x, auto&&, auto&& out) { out[0] = x[0]; }),
          goal, soft);
    }
    problem.AddStage(last.Build());
    return problem;
  }
};

// What holds the state or control now still does after a small disturbance.
// What is not reached, or is violated at a constant price, does not count.
TEST(GainsTest, KnowWhichConstraintsHold) {
  struct Example {
    TwoSteps problem;
    double first, second;  // Gains.
  };
  const double inf = kInfinity;
  const std::vector<Example> examples = {
      {{}, -0.5, -1.0},
      {{.goal_by_bounds = true}, -0.5, -1.0},
      // At rest in the goal, where all multipliers are zero.
      {{.start = 0.0}, -0.5, -1.0},
      {{.start = 0.0, .goal_by_bounds = true}, -0.5, -1.0},
      {{.goal_upper = inf}, -0.5, -1.0},
      {{.goal_upper = inf, .goal_by_bounds = true}, -0.5, -1.0},
      {{.goal_lower = -inf}, 0.0, 0.0},
      {{.goal_lower = -inf, .soft = L2Penalty{.weight = 1.0}}, 0.0, 0.0},
      {{.goal_lower = -inf, .goal_by_bounds = true}, 0.0, 0.0},
      {{.limit = 10.0}, -0.5, -1.0},
      {{.limit = 10.0, .limit_by_row = true}, -0.5, -1.0},
      {{.limit = 0.2}, 0.0, -1.0},
      {{.limit = 0.2, .limit_by_row = true}, 0.0, -1.0},
      // The price is too low to get there.
      {{.soft = L1Penalty{.weight = 0.2}}, 0.0, 0.0},
      {{.goal_upper = inf, .soft = L1Penalty{.weight = 0.2}}, 0.0, 0.0},
      {{.soft = L1Penalty{.weight = 10.0}}, -0.5, -1.0},
      {{.soft = L1Penalty{.weight = 1e7}, .cost = 1e6}, -0.5, -1.0},
      {{.goal_upper = inf, .soft = L1Penalty{.weight = 10.0}}, -0.5, -1.0},
      // A spring.
      {{.soft = L2Penalty{.weight = 1.0}}, -1.0 / 3.0, -0.5},
      {{.goal_upper = inf, .soft = L2Penalty{.weight = 1.0}}, -1.0 / 3.0, -0.5},
      // The units of the cost do not matter.
      {{.cost = 1e6}, -0.5, -1.0},
      {{.limit = 0.2, .limit_by_row = true, .cost = 1e6}, 0.0, -1.0},
  };
  SolverConfig box_controls = presets::Ddp();
  box_controls.step = NonlinearRollout{.box_controls = true};
  for (SolverConfig config :
       {presets::InteriorPoint(), presets::ProximalAl(),
        presets::LevenbergMarquardt(), presets::Ddp(), box_controls,
        presets::FilterSqp(), presets::FunnelSqp(), presets::Slqp()}) {
    for (size_t i = 0; i < examples.size(); ++i) {
      const auto& [problem, first, second] = examples[i];
      SCOPED_TRACE(testing::Message() << "example " << i << "\n"
                                      << ToText(config));
      if (IsQpOrLp(config.subproblem) && problem.soft.has_value() &&
          std::holds_alternative<L2Penalty>(*problem.soft)) {
        continue;  // QP solvers have no soft rows of this kind.
      }
      auto solver = Solver::Create(problem.Build(), config);
      ASSERT_TRUE(solver.ok()) << solver.status();
      Trajectory guess = solver->MakeTrajectory();
      // The second solve starts at the solution.
      for (const bool again : {false, true}) {
        SCOPED_TRACE(again);
        const SolveResult result = solver->Solve(guess);
        ASSERT_EQ(result.status, SolveStatus::kConverged);
        ASSERT_EQ(result.gains.size(), 3);
        EXPECT_NEAR(result.gains[0](0, 0), first, 1e-3);
        EXPECT_NEAR(result.gains[1](0, 0), second, 1e-3);
        guess = result.solution;
      }
    }
  }
}

// The QP stops a little inside of the limits, and multipliers are tiny too.
TEST(GainsTest, KnowWhatHoldsWithATinyCost) {
  OcpProblem problem(Eigen::VectorXd::Constant(1, 1.0));
  for (int k = 0; k < 4; ++k) {
    StageBuilder stage(Euclidean(1), 2);
    stage.SetDynamics(Autodiff(1, [](auto&& x, auto&& u, auto&& next) {
      next[0] = x[0] + u[0] + 0.5 * u[1];
    }));
    stage.AddResidual("size",
                      Autodiff(3,
                               [](auto&& x, auto&& u, auto&& out) {
                                 out[0] = x[0];
                                 out[1] = u[0];
                                 out[2] = u[1];
                               }),
                      LeastSquares{.weight = 1e-6});
    stage.SetControlBounds({.lower = -0.2, .upper = 0.2});
    problem.AddStage(stage.Build());
  }
  problem.AddStage(StageBuilder(Euclidean(1), 0).Build());
  SolverConfig config = presets::FilterSqp();
  config.subproblem = QpSolver{.backend = QpBackendType::kInterior};
  config.tolerances = {.primal = 1e-9, .dual = 1e-9, .complementarity = 1e-9};
  auto solver = Solver::Create(std::move(problem), config);
  ASSERT_TRUE(solver.ok()) << solver.status();
  const SolveResult result = solver->Solve(solver->MakeTrajectory());
  ASSERT_EQ(result.status, SolveStatus::kConverged);
  ASSERT_EQ(result.gains.size(), 5);
  // All of these controls are at their limits.
  EXPECT_LT(result.gains[0].norm(), 1e-3);
  EXPECT_LT(result.gains[1].norm(), 1e-3);
}

INSTANTIATE_TEST_SUITE_P(Presets, ControlLoopTest,
                         testing::Values(presets::InteriorPoint,
                                         presets::ProximalAl, presets::Ddp,
                                         SqpByStages));

}  // namespace
}  // namespace slop
