// Programs as users write them, to show that the interface allows them. Those
// that can run do so in tests at the end. The others are inline functions that
// nobody calls: they are checked but not linked.

#include <cstdio>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/check_derivatives.h"
#include "slop/problem/integrate.h"
#include "slop/problem/nlp_builder.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/phase.h"
#include "slop/problem/stage_builder.h"
#include "slop/solver/check_config.h"
#include "slop/solver/presets.h"
#include "slop/solver/progress_printer.h"
#include "slop/solver/solver.h"

namespace doc_examples {

constexpr double kTimeStep = 0.05;

inline absl::StatusOr<slop::SolveResult> Pendulum(
    const Eigen::VectorXd& initial_state,
    const slop::SolverConfig& config = slop::presets::ProximalAl()) {
  auto pendulum = [](auto&& q, auto&& /*v*/, auto&& u, auto&& a) {
    using std::sin;
    a[0] = u[0] - 9.81 * sin(q[0]);
  };
  auto torque = [](auto&& /*x*/, auto&& u, auto&& out) { out[0] = u[0]; };
  auto upright = [](auto&& x, auto&& /*u*/, auto&& out) {
    out[0] = x[0] - std::numbers::pi;
    out[1] = x[1];
  };

  // 1. Describe the stages.
  slop::StageBuilder swing(slop::Euclidean(2), /*num_controls=*/1);
  swing.SetDynamics(
      slop::IntegrateAcceleration(slop::Autodiff(1, pendulum), kTimeStep));
  swing.AddResidual("effort", slop::Autodiff(1, torque),
                    slop::LeastSquares{.weight = 0.05});
  swing.SetControlBounds({.lower = -5.0, .upper = 5.0});

  slop::StageBuilder goal(slop::Euclidean(2), /*num_controls=*/0);
  goal.AddConstraint("upright", slop::Autodiff(2, upright), slop::Equal(0.0));

  // 2. Assemble the horizon.
  slop::OcpProblem problem(initial_state);
  problem.AddStages(*swing.Build(), 80);
  problem.AddStages(*goal.Build(), 1);
  slop::Trajectory guess = problem.MakeTrajectory();

  // 3. Choose an algorithm and solve.
  absl::StatusOr<slop::Solver> solver =
      slop::Solver::Create(std::move(problem), config);
  if (!solver.ok()) return solver.status();
  return solver->Solve(guess);
}

// One meter from rest to rest in the least time, with a bounded acceleration
// and a small price for using it.
inline absl::StatusOr<slop::SolveResult> LeastTime() {
  auto cart = [](auto&& x, auto&& u, auto&& dx) {
    dx[0] = x[1];
    dx[1] = u[0];
  };
  auto effort = [](auto&& /*x*/, auto&& u, auto&& out) {
    out[0] = 1e-3 * u[0] * u[0];
  };
  auto duration = [](auto&& /*x*/, auto&& /*u*/, auto&& p, auto&& out) {
    out[0] = p[0];
  };
  auto arrived = [](auto&& x, auto&& /*u*/, auto&& out) {
    out[0] = x[0] - 1.0;
    out[1] = x[1];
  };

  // Parameter 0 is the whole duration, so an interval lasts a 40th of it.
  const auto h = slop::StepLength::Parameter(0, 1.0 / 40);
  slop::StageBuilder move(slop::Euclidean(2), /*num_controls=*/1,
                          /*num_parameters=*/1);
  move.SetDynamics(slop::Integrate(slop::Autodiff(2, cart), h));
  move.AddCost("effort", slop::RunningCost(slop::Autodiff(1, effort), h));
  move.SetControlBounds({.lower = -1.0, .upper = 1.0});
  slop::StageBuilder goal(slop::Euclidean(2), /*num_controls=*/0,
                          /*num_parameters=*/1);
  goal.AddConstraint("arrived", slop::Autodiff(2, arrived), slop::Equal(0.0));
  goal.AddCost("duration", slop::Autodiff(1, duration));

  slop::OcpProblem problem(Eigen::Vector2d(0.0, 0.0));
  problem.AddStages(*move.Build(), 40);
  problem.AddStages(*goal.Build(), 1);
  problem.SetParameterBounds({.lower = 0.1});
  slop::Trajectory guess = problem.MakeTrajectory();
  guess.parameters()[0] = 1.0;

  absl::StatusOr<slop::Solver> solver =
      slop::Solver::Create(std::move(problem), slop::presets::InteriorPoint());
  if (!solver.ok()) return solver.status();
  return solver->Solve(guess);
}

inline std::unique_ptr<slop::Nlp> BuildNlp(const Eigen::VectorXd& lower,
                                           const Eigen::VectorXd& upper) {
  auto f = [](const slop::ConstVectorRef& x) { return x.squaredNorm(); };
  auto gradient = [](const slop::ConstVectorRef& x, slop::VectorRef out) {
    out = 2.0 * x;
  };
  auto product = [](const slop::ConstVectorRef& x, slop::VectorRef out) {
    out[0] = x.prod();
  };
  auto sphere = [](const slop::ConstVectorRef& x, slop::VectorRef out) {
    out[0] = x.squaredNorm();
  };
  auto sphere_jacobian = [](const slop::ConstVectorRef& x,
                            slop::MatrixRef jacobian) {
    jacobian.dense().row(0) = 2.0 * x.transpose();
  };
  slop::NlpBuilder builder(/*num_variables=*/4);
  builder.SetBounds(lower, upper);
  builder.SetObjective(f, gradient);  // Analytic.
  builder.AddConstraint("product", 1, product, slop::FiniteDifference{},
                        {.lower = 25.0});
  builder.AddConstraint("sphere", 1, sphere, sphere_jacobian,
                        slop::Equal(40.0));
  builder.SetHessian(slop::FiniteDifference{});  // Or a function, or neither.
  return builder.Build();
}

// Shared kinematics, blocks, bounds given as expressions, soft constraints.
struct ForwardKinematics {
  void Compute(const slop::StagePoint& at) { hand = at.x.head(2); }
  Eigen::Vector2d hand;
};

class HandError final : public slop::StageTerm {
 public:
  HandError(slop::Shared<ForwardKinematics> kinematics,
            const Eigen::Vector2d& target)
      : kinematics_(kinematics), target_(target) {}
  slop::Index size() const override { return 2; }
  void Evaluate(const slop::StagePoint&, const slop::SharedValues& shared,
                slop::VectorRef values,
                slop::MatrixRef* jacobian) const override {
    values = kinematics_(shared).hand - target_;
    if (jacobian != nullptr) jacobian->dense().leftCols(2).setIdentity();
  }

 private:
  slop::Shared<ForwardKinematics> kinematics_;
  Eigen::Vector2d target_;
};

inline std::unique_ptr<slop::Stage> BuildArm(
    const Eigen::VectorXd& max_torque) {
  slop::StageBuilder stage(slop::Euclidean(4), /*num_controls=*/2);
  stage.SetControlBounds({.lower = -max_torque, .upper = max_torque});
  stage.SetDynamics(slop::Autodiff(4, [](auto&& x, auto&& u, auto&& next) {
    for (int i = 0; i < 2; ++i) {
      next[2 + i] = x[2 + i] + kTimeStep * u[i];
      next[i] = x[i] + kTimeStep * next[2 + i];
    }
  }));
  auto kinematics = stage.Share(ForwardKinematics());
  const auto hand =
      std::make_shared<HandError>(kinematics, Eigen::Vector2d(1.0, 0.0));
  stage.AddResidual("hand", hand, slop::LeastSquares{.weight = 10.0});
  stage.AddConstraint("clearance", hand, {.lower = 0.02},
                      slop::L1Penalty{.weight = 100.0});
  return stage.Build();
}

inline std::unique_ptr<slop::Nlp> BuildBlocks() {
  auto distance = [](auto&& pose, auto&& point, auto&& out) {
    out[0] = pose[0] - point[0];
  };
  auto height = [](auto&& pose, auto&& out) { out[0] = pose[2]; };
  slop::NlpBuilder builder;
  const slop::BlockId pose = builder.AddVariables(slop::Euclidean(6));
  const slop::BlockId point = builder.AddVariables(3);
  builder.AddResidual("distance", slop::Autodiff(1, distance),
                      slop::Huber{.delta = 1.0}, {pose, point});
  builder.AddConstraint("clearance", slop::Autodiff(1, height), {.lower = 0.02},
                        {pose});
  return builder.Build();
}

class ArmStage : public slop::Stage {
 public:
  void set_target(const Eigen::Vector2d&) {}
  Eigen::Vector2d hand_position() const { return {}; }
};

inline slop::SolveResult Mpc(slop::Solver& solver, slop::Index k,
                             const Eigen::VectorXd& measured_state,
                             slop::SolveResult previous) {
  solver.SetInitialState(measured_state).IgnoreError();
  solver.stage<ArmStage>(k).set_target(Eigen::Vector2d::Zero());
  solver.ShiftHorizon().IgnoreError();
  slop::Solver::ShiftHorizon(&previous.solution);
  return solver.Solve(previous.solution);
}

class DrawArm : public slop::Observer {
 public:
  explicit DrawArm(slop::Index horizon) : horizon_(horizon) {}

  slop::Action OnIteration(const slop::IterationView& view) override {
    for (slop::Index k = 0; k < horizon_; ++k) {
      sum_ += view.stage<ArmStage>(k).hand_position();
    }
    return sum_.norm() > 1.0 ? slop::Action::kStop : slop::Action::kContinue;
  }

 private:
  slop::Index horizon_;
  Eigen::Vector2d sum_ = Eigen::Vector2d::Zero();
};

class ObjectiveHistory : public slop::Observer {
 public:
  void OnStart(const slop::StartView&) override { objective.clear(); }
  slop::Action OnIteration(const slop::IterationView& view) override {
    objective.push_back(view.objective);
    return slop::Action::kContinue;
  }
  std::vector<double> objective;
};

class LargestVariable : public slop::Observer {
 public:
  slop::Action OnIteration(const slop::IterationView& view) override {
    std::printf("%4d  %10.3e\n", view.iteration,
                view.x->lpNorm<Eigen::Infinity>());
    return slop::Action::kContinue;
  }
};

inline void Configure(const slop::OcpProblem& problem, slop::Solver& solver) {
  auto config = slop::presets::InteriorPoint();
  config.inequalities = slop::Barrier{.mu0 = 0.1};
  config.tolerances.primal = 1e-8;
  const std::string text = slop::ToText(config);
  const absl::StatusOr<slop::SolverConfig> same = slop::ConfigFromText(text);
  for (const slop::ConfigIssue& issue : slop::CheckConfig(problem, *same)) {
    std::cerr << issue.field << ": " << issue.message << "\n";
  }
  solver.AddObserver(std::make_shared<DrawArm>(20));
}

TEST(DocExamplesTest, PendulumSwingsUp) {
  const auto result =
      Pendulum(Eigen::Vector2d(0.0, 0.0), slop::presets::InteriorPoint());
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->status, slop::SolveStatus::kConverged);
  const Eigen::VectorXd& x = result->solution.x;
  EXPECT_NEAR(x[x.size() - 2], std::numbers::pi, 1e-5);
  EXPECT_NEAR(x[x.size() - 1], 0.0, 1e-5);
}

TEST(DocExamplesTest, LeastTimeIsFound) {
  const auto result = LeastTime();
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->status, slop::SolveStatus::kConverged)
      << slop::ToString(result->status);
  // Full acceleration for one second, then full braking. RK4 is exact for it.
  const Eigen::VectorXd& x = result->solution.x;
  // The barrier stays a little inside the bounds, at the default tolerance.
  EXPECT_NEAR(x[x.size() - 1], 2.0, 1e-4);
  EXPECT_NEAR(result->objective, 2.0 + 2.0 * 1e-3, 1e-4);
}

TEST(DocExamplesTest, NlpSolves) {
  const Eigen::VectorXd ones = Eigen::VectorXd::Ones(4);
  auto solver = slop::Solver::Create(BuildNlp(ones, 5.0 * ones),
                                     slop::presets::InteriorPoint());
  ASSERT_TRUE(solver.ok()) << solver.status();
  const slop::SolveResult result =
      solver->Solve(Eigen::Vector4d(1.0, 5.0, 5.0, 1.0));
  EXPECT_EQ(result.status, slop::SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.x.squaredNorm(), 40.0, 1e-5);
  EXPECT_GE(result.solution.x.prod(), 25.0 - 1e-5);
}

TEST(DocExamplesTest, ObserversOfYourOwn) {
  const Eigen::VectorXd ones = Eigen::VectorXd::Ones(4);
  auto solver = slop::Solver::Create(BuildNlp(ones, 5.0 * ones),
                                     slop::presets::InteriorPoint());
  ASSERT_TRUE(solver.ok()) << solver.status();
  auto history = std::make_shared<ObjectiveHistory>();
  solver->AddObserver(history);
  solver->AddObserver(std::make_shared<LargestVariable>());
  solver->AddObserver(std::make_shared<slop::ProgressPrinter>());
  for (int solve = 0; solve < 2; ++solve) {
    const slop::SolveResult result =
        solver->Solve(Eigen::Vector4d(1.0, 5.0, 5.0, 1.0));
    EXPECT_EQ(history->objective.size(), result.stats.iterations + 1);
    EXPECT_EQ(history->objective.back(), result.objective);
  }
}

TEST(DocExamplesTest, ArmSolves) {
  slop::OcpProblem problem(Eigen::Vector4d(0.2, 0.3, 0.0, 0.0));
  problem.AddStages(*BuildArm(Eigen::Vector2d(3.0, 2.0)), 20);
  problem.AddStages(*slop::StageBuilder(slop::Euclidean(4), 0).Build(), 1);
  const slop::Trajectory guess = problem.MakeTrajectory();
  auto solver =
      slop::Solver::Create(std::move(problem), slop::presets::InteriorPoint());
  ASSERT_TRUE(solver.ok()) << solver.status();
  const slop::SolveResult result = solver->Solve(guess);
  EXPECT_EQ(result.status, slop::SolveStatus::kConverged)
      << slop::ToString(result.status);
}

TEST(DocExamplesTest, ScalarAndVectorBounds) {
  const Eigen::VectorXd v = Eigen::Vector2d(1.0, 2.0);
  const slop::Bounds bounds = {.lower = -v, .upper = 3.0};
  EXPECT_EQ(bounds.lower.Expand(2)[1], -2.0);
  EXPECT_EQ(bounds.upper.Expand(2)[1], 3.0);
  EXPECT_FALSE(bounds.lower.Fits(3));
  EXPECT_EQ(slop::Bounds{}.upper.Expand(1)[0], slop::kInfinity);
}

// From rest and a guess of zeros, with the preset that the example uses.
TEST(DocExamplesTest, ProximalAlSwingsUpThePendulum) {
  const auto result = Pendulum(Eigen::Vector2d::Zero());
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->status, slop::SolveStatus::kConverged)
      << result->stats.iterations << " iterations";
  RecordProperty("iterations", static_cast<int>(result->stats.iterations));
}

// A cart with a pole swings up in 2 s. x = [cart, pole, their rates].
TEST(DocExamplesTest, SwingUpInContinuousTime) {
  auto acceleration = [](auto&& q, auto&& v, auto&& u, auto&& a) {
    using std::cos, std::sin;
    const auto s = sin(q[1]), c = cos(q[1]);
    const auto d = 1.0 + 0.3 * s * s;
    a[0] = (u[0] + 0.3 * s * (0.5 * v[1] * v[1] + 9.81 * c)) / d;
    a[1] =
        -(u[0] * c + 0.15 * v[1] * v[1] * c * s + 1.3 * 9.81 * s) / (0.5 * d);
  };
  auto effort = [](auto&& /*x*/, auto&& u, auto&& out) { out[0] = 0.1 * u[0]; };
  auto away = [](auto&& x, auto&& /*u*/, auto&& out) {
    out[0] = 10.0 * x[0] * x[0];
  };
  auto upright = [](auto&& x, auto&& /*u*/, auto&& out) {
    out[0] = x[0];
    out[1] = x[1] - std::numbers::pi;
    out[2] = x[2];
    out[3] = x[3];
  };
  slop::Phase swing(slop::Euclidean(4), /*num_controls=*/1);
  swing.SetAcceleration(slop::Autodiff(2, acceleration));
  swing.AddResidual("effort", slop::Autodiff(1, effort));
  swing.AddCost("away", slop::Autodiff(1, away));
  const Eigen::Vector4d limit(slop::kInfinity, slop::kInfinity, slop::kInfinity,
                              6.0);  // Of the turning rate.
  swing.SetStateBounds({.lower = -limit, .upper = limit});
  swing.SetControlBounds({.lower = -20.0, .upper = 20.0});
  slop::StageBuilder goal(slop::Euclidean(4), /*num_controls=*/0);
  goal.AddConstraint("upright", slop::Autodiff(4, upright), slop::Equal(0.0));

  slop::OcpProblem problem(Eigen::Vector4d::Zero());
  swing.AddStages({.intervals = 20, .duration = 2.0, .steps = 5}, &problem);
  problem.AddStage(goal.Build());

  slop::Trajectory guess = problem.MakeTrajectory();
  for (int k = 1; k <= 20; ++k) guess.state(k)[1] = std::numbers::pi * k / 20;
  auto solver =
      slop::Solver::Create(std::move(problem), slop::presets::InteriorPoint());
  ASSERT_TRUE(solver.ok()) << solver.status();
  const slop::SolveResult result = solver->Solve(guess);
  EXPECT_EQ(result.status, slop::SolveStatus::kConverged)
      << slop::ToString(result.status);
  EXPECT_NEAR(result.objective, 2.176, 1e-3);
}

// One meter from rest to rest takes 2 s if the acceleration is at most 1.
TEST(DocExamplesTest, LeastTimeOfAPhase) {
  auto cart = [](auto&& x, auto&& u, auto&& dx) {
    dx[0] = x[1];
    dx[1] = u[0];
  };
  auto duration = [](auto&& /*x*/, auto&& /*u*/, auto&& p, auto&& out) {
    out[0] = p[0];
  };
  auto arrived = [](auto&& x, auto&& /*u*/, auto&& out) {
    out[0] = x[0] - 1.0;
    out[1] = x[1];
  };
  slop::Phase move(slop::Euclidean(2), /*num_controls=*/1,
                   /*num_parameters=*/1);
  move.SetRate(slop::Autodiff(2, cart));
  move.SetControlBounds({.lower = -1.0, .upper = 1.0});
  slop::StageBuilder goal(slop::Euclidean(2), /*num_controls=*/0,
                          /*num_parameters=*/1);
  goal.AddConstraint("arrived", slop::Autodiff(2, arrived), slop::Equal(0.0));
  goal.AddCost("duration", slop::Autodiff(1, duration));
  slop::OcpProblem problem(Eigen::Vector2d::Zero());
  move.AddStages(
      {.intervals = 10, .duration = slop::StepLength::Parameter(0), .steps = 2},
      &problem);
  problem.AddStage(goal.Build());
  problem.SetParameterBounds({.lower = 0.1});
  slop::Trajectory guess = problem.MakeTrajectory();
  guess.parameters()[0] = 1.0;
  auto solver =
      slop::Solver::Create(std::move(problem), slop::presets::InteriorPoint());
  ASSERT_TRUE(solver.ok()) << solver.status();
  const slop::SolveResult result = solver->Solve(guess);
  EXPECT_EQ(result.status, slop::SolveStatus::kConverged)
      << slop::ToString(result.status);
  EXPECT_NEAR(result.solution.parameters()[0], 2.0, 1e-5);
}

TEST(DocExamplesTest, FiniteDifferences) {
  slop::StageBuilder swing(slop::Euclidean(2), /*num_controls=*/1);
  auto pendulum = [](const slop::StagePoint& at, slop::VectorRef next) {
    next[0] = at.x[0] + 0.05 * at.x[1];
    next[1] = at.x[1] + 0.05 * (at.u[0] - 9.81 * std::sin(at.x[0]));
  };
  swing.SetDynamics(/*size=*/2, pendulum, slop::FiniteDifference{});
  auto effort = [](const slop::StagePoint& at, slop::VectorRef out) {
    out[0] = 0.5 * at.u[0] * at.u[0];
  };
  swing.AddCost("effort", effort, slop::FiniteDifference{});
  slop::StageBuilder goal(slop::Euclidean(2), /*num_controls=*/0);
  goal.SetStateBounds(slop::Equal(Eigen::Vector2d(std::numbers::pi, 0.0)));
  slop::OcpProblem problem(Eigen::Vector2d(0.0, 0.0));
  problem.AddStages(*swing.Build(), 40);
  problem.AddStage(goal.Build());
  const slop::Trajectory guess = problem.MakeTrajectory();
  auto solver =
      slop::Solver::Create(std::move(problem), slop::presets::InteriorPoint());
  ASSERT_TRUE(solver.ok()) << solver.status();
  const slop::SolveResult result = solver->Solve(guess);
  EXPECT_EQ(result.status, slop::SolveStatus::kConverged)
      << slop::ToString(result.status);
}

// An arc of radius 1.5 from (0, 0) to (0, 3).
void GuessHalfCircle(slop::Trajectory* trajectory) {
  slop::Trajectory& guess = *trajectory;
  for (int k = 0; k <= 30; ++k) {
    const double angle = std::numbers::pi * k / 30;
    guess.state(k) = Eigen::Vector3d(1.5 * std::sin(angle),
                                     1.5 - 1.5 * std::cos(angle), angle);
    if (k < 30) guess.control(k)[0] = 1.0 / 1.5;
  }
}

// A car that drives at constant speed and turns with a radius of at least 1
// comes back beside its start, in the least time.
TEST(DocExamplesTest, GuessOfACurvedPath) {
  auto car = [](auto&& x, auto&& u, auto&& dx) {
    using std::cos;
    using std::sin;
    dx[0] = cos(x[2]);
    dx[1] = sin(x[2]);
    dx[2] = u[0];
  };
  auto duration = [](auto&& /*x*/, auto&& /*u*/, auto&& p, auto&& out) {
    out[0] = p[0];
  };
  slop::Phase drive(slop::Euclidean(3), /*num_controls=*/1,
                    /*num_parameters=*/1);
  drive.SetRate(slop::Autodiff(3, car));
  drive.SetControlBounds({.lower = -1.0, .upper = 1.0});
  slop::StageBuilder goal(slop::Euclidean(3), /*num_controls=*/0,
                          /*num_parameters=*/1);
  goal.SetStateBounds(slop::Equal(Eigen::Vector3d(0.0, 3.0, std::numbers::pi)));
  goal.AddCost("duration", slop::Autodiff(1, duration));
  for (const bool from_arc : {false, true}) {
    slop::OcpProblem problem(Eigen::Vector3d::Zero());
    drive.AddStages({.intervals = 30,
                     .duration = slop::StepLength::Parameter(0),
                     .steps = 2},
                    &problem);
    problem.AddStage(goal.Build());
    problem.SetParameterBounds({.lower = 0.1});
    slop::Trajectory guess = problem.MakeTrajectory();
    guess.parameters()[0] = 5.0;
    if (from_arc) GuessHalfCircle(&guess);
    auto solver = slop::Solver::Create(std::move(problem),
                                       slop::presets::InteriorPoint());
    ASSERT_TRUE(solver.ok()) << solver.status();
    const slop::SolveResult result = solver->Solve(guess);
    EXPECT_EQ(result.status, slop::SolveStatus::kConverged)
        << slop::ToString(result.status);
    EXPECT_NEAR(result.solution.parameters()[0], 4.1416, 1e-3);
    std::printf("%s: %d iterations\n", from_arc ? "arc" : "default",
                result.stats.iterations);
  }
}

// The same phase with small steps first and larger ones after that.
TEST(DocExamplesTest, NumberOfStepsDiffersAlongTheMotion) {
  auto pendulum = [](auto&& x, auto&& u, auto&& rate) {
    using std::sin;
    rate[0] = x[1];
    rate[1] = u[0] - 9.81 * sin(x[0]);
  };
  auto torque = [](auto&& /*x*/, auto&& u, auto&& out) { out[0] = u[0]; };
  slop::Phase swing(slop::Euclidean(2), /*num_controls=*/1);
  swing.SetRate(slop::Autodiff(2, pendulum));
  swing.AddResidual("effort", slop::Autodiff(1, torque));
  slop::StageBuilder goal(slop::Euclidean(2), /*num_controls=*/0);
  goal.SetStateBounds(slop::Equal(Eigen::Vector2d(std::numbers::pi, 0.0)));

  slop::OcpProblem problem(Eigen::Vector2d(0.0, 0.0));
  swing.AddStages({.intervals = 10, .duration = 0.5, .steps = 8}, &problem);
  swing.AddStages({.intervals = 15, .duration = 1.5, .steps = 2}, &problem);
  problem.AddStage(goal.Build());
  EXPECT_EQ(problem.num_stages(), 26);
  const slop::Trajectory guess = problem.MakeTrajectory();

  auto solver =
      slop::Solver::Create(std::move(problem), slop::presets::InteriorPoint());
  ASSERT_TRUE(solver.ok()) << solver.status();
  const slop::SolveResult result = solver->Solve(guess);
  EXPECT_EQ(result.status, slop::SolveStatus::kConverged)
      << slop::ToString(result.status);
}

}  // namespace doc_examples
