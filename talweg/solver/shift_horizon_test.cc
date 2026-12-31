// A solver whose horizon was shifted must be the solver of the later problem.

#include <cmath>
#include <memory>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "talweg/problem/autodiff.h"
#include "talweg/problem/manifold.h"
#include "talweg/problem/ocp_problem.h"
#include "talweg/problem/stage_builder.h"
#include "talweg/solver/presets.h"
#include "talweg/solver/solver.h"

namespace talweg {
namespace {

constexpr int kHorizon = 8;
constexpr double kStep = 0.2;

std::shared_ptr<const Manifold> Body() {
  return Product({Euclidean(1), UnitQuaternion()});
}

// The stage at time step `time` of a body that slides and turns after a target.
// While it is stuck, which adds a row, it cannot slide.
std::unique_ptr<Stage> MakeStage(int time, bool stuck, bool last) {
  StageBuilder builder(Body(), last ? 0 : 4);
  const double angle = 0.3 * time * kStep;
  const auto track = [=](auto&& x, auto& out) {
    out[0] = 3.0 * (x[0] - std::sin(time * kStep));
    // Twice the vector part of target^-1 * q, for a turn about z.
    const double c = std::cos(angle / 2), s = std::sin(angle / 2);
    out[1] = 4.0 * (c * x[1] + s * x[2]);
    out[2] = 4.0 * (c * x[2] - s * x[1]);
    out[3] = 4.0 * (c * x[3] - s * x[4]);
  };
  if (last) {
    builder.AddResidual(
        "track",
        Autodiff(4, [track](auto&& x, auto&&, auto&& out) { track(x, out); }));
    return builder.Build();
  }
  builder.SetDynamics(Autodiff(5, [](auto&& x, auto&& u, auto&& next) {
    using std::sqrt;
    next[0] = x[0] + kStep * u[0];
    // q * (w dt / 2, 1), normalized.
    const auto a = 0.5 * kStep * u[1], b = 0.5 * kStep * u[2],
               c = 0.5 * kStep * u[3];
    const auto n = 1.0 / sqrt(1.0 + a * a + b * b + c * c);
    next[1] = n * (x[1] + x[4] * a + x[2] * c - x[3] * b);
    next[2] = n * (x[2] + x[4] * b + x[3] * a - x[1] * c);
    next[3] = n * (x[3] + x[4] * c + x[1] * b - x[2] * a);
    next[4] = n * (x[4] - x[1] * a - x[2] * b - x[3] * c);
  }));
  builder.AddResidual("track",
                      Autodiff(8, [track](auto&& x, auto&& u, auto&& out) {
                        track(x, out);
                        for (int i = 0; i < 4; ++i) out[4 + i] = 0.1 * u[i];
                      }));
  builder.SetControlBounds({.lower = -0.8, .upper = 0.8});
  if (stuck) {
    builder.AddConstraint(
        "stuck",
        Autodiff(1, [](auto&&, auto&& u, auto&& out) { out[0] = u[0]; }),
        Equal(0.0));
  }
  return builder.Build();
}

bool IsStuck(int time) { return time % 7 == 2 || time % 7 == 3; }

Eigen::VectorXd Start(double x) {
  Eigen::VectorXd state(5);
  state << x, 0.1, 0.0, 0.0, std::sqrt(0.99);
  return state;
}

OcpProblem ProblemAt(int time, bool contacts, double x) {
  OcpProblem problem(Start(x));
  for (int k = 0; k <= kHorizon; ++k) {
    problem.AddStage(MakeStage(time + k,
                               contacts && k < kHorizon && IsStuck(time + k),
                               k == kHorizon));
  }
  return problem;
}

class ShiftHorizonContactsTest : public testing::TestWithParam<bool> {};

TEST_P(ShiftHorizonContactsTest, IsTheSolverOfTheNextProblem) {
  const bool contacts = GetParam();
  for (const SolverConfig& config :
       {presets::InteriorPoint(), presets::ProximalAl()}) {
    auto solver = Solver::Create(ProblemAt(0, contacts, 0.1), config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    SolveResult last =
        solver->Solve(ProblemAt(0, contacts, 0.1).MakeTrajectory());
    ASSERT_EQ(last.status, SolveStatus::kConverged);
    for (int time = 1; time < 12; ++time) {
      SCOPED_TRACE(time);
      const int end = time + kHorizon;
      const absl::Status status = solver->ShiftHorizon(
          MakeStage(end - 1, contacts && IsStuck(end - 1), false),
          MakeStage(end, false, true), &last.solution);
      ASSERT_TRUE(status.ok()) << status;
      const double x = last.solution.state(0)[0] + 0.01;
      ASSERT_TRUE(solver->SetInitialState(Start(x)).ok());

      OcpProblem problem = ProblemAt(time, contacts, x);
      EXPECT_EQ(last.solution.x.size(), problem.MakeTrajectory().x.size());
      auto fresh = Solver::Create(std::move(problem), config);
      ASSERT_TRUE(fresh.ok()) << fresh.status();
      const SolveResult expected = fresh->Solve(last.solution);
      const SolveResult result = solver->Solve(last.solution);
      EXPECT_EQ(result.status, SolveStatus::kConverged);
      EXPECT_EQ(result.stats.iterations, expected.stats.iterations);
      EXPECT_EQ(result.solution.x, expected.solution.x);
      EXPECT_EQ(result.solution.lambda, expected.solution.lambda);
      EXPECT_EQ(result.solution.z, expected.solution.z);
      last = result;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Contacts, ShiftHorizonContactsTest, testing::Bool());

TEST(ShiftHorizonTest, RepeatsTheLastRunningStage) {
  const SolverConfig config = presets::InteriorPoint();
  auto solver = Solver::Create(ProblemAt(0, true, 0.1), config);
  ASSERT_TRUE(solver.ok()) << solver.status();
  ASSERT_TRUE(solver->ShiftHorizon().ok());
  OcpProblem expected(Start(0.1));
  for (int time = 1; time < kHorizon; ++time) {
    expected.AddStage(MakeStage(time, IsStuck(time), false));
  }
  expected.AddStage(MakeStage(kHorizon - 1, IsStuck(kHorizon - 1), false));
  expected.AddStage(MakeStage(kHorizon, false, true));
  const Trajectory guess = expected.MakeTrajectory();
  auto fresh = Solver::Create(std::move(expected), config);
  ASSERT_TRUE(fresh.ok()) << fresh.status();
  EXPECT_EQ(solver->Solve(guess).solution.x, fresh->Solve(guess).solution.x);
}

// A stage that says one thing about "stuck" where the others say another.
std::unique_ptr<Stage> SoftStage() {
  StageBuilder builder(Body(), 4);
  builder.SetDynamics(Autodiff(5, [](auto&& x, auto&& u, auto&& next) {
    for (int i = 0; i < 5; ++i) next[i] = x[i];
    next[0] = x[0] + u[0];
  }));
  builder.AddConstraint(
      "stuck", Autodiff(1, [](auto&&, auto&& u, auto&& out) { out[0] = u[0]; }),
      Equal(0.0), L2Penalty{.weight = 2.0});
  return builder.Build();
}

TEST(ShiftHorizonTest, AnErrorChangesNothing) {
  auto solver =
      Solver::Create(ProblemAt(0, true, 0.1), presets::InteriorPoint());
  ASSERT_TRUE(solver.ok()) << solver.status();
  const SolveResult before =
      solver->Solve(ProblemAt(0, true, 0.1).MakeTrajectory());
  Trajectory guess = before.solution;

  // Found by the problem, and only by the evaluator.
  const absl::Status wrong_size = solver->ShiftHorizon(
      nullptr, StageBuilder(Euclidean(2), 0).Build(), &guess);
  EXPECT_EQ(wrong_size.code(), absl::StatusCode::kInvalidArgument);
  const absl::Status mixed =
      solver->ShiftHorizon(SoftStage(), MakeStage(3, false, true), &guess);
  EXPECT_THAT(mixed.message(), testing::HasSubstr("soft in one stage"));

  EXPECT_EQ(guess.x, before.solution.x);
  const SolveResult after =
      solver->Solve(ProblemAt(0, true, 0.1).MakeTrajectory());
  EXPECT_EQ(after.solution.x, before.solution.x);
  EXPECT_EQ(after.stats.iterations, before.stats.iterations);
}

}  // namespace
}  // namespace talweg
