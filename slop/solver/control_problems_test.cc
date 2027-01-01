// Whole solves of small control problems. Riccati must take a method through
// the same iterates as a sparse LDL, which knows nothing about stages.

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/manifold.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/stage_builder.h"
#include "slop/solver/config_test_util.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace slop {
namespace {

struct Options {
  bool free_time = false;
  bool free_speed = false;  // Of the first state.
  bool redundant = false;   // Every equality twice, in other units.
  double torque = 6.0;
  double target = 1.0;
};

// Moves a damped pendulum to an angle, in 20 steps.
OcpProblem Pendulum(const Options& options) {
  constexpr int kSteps = 20;
  const Index np = options.free_time ? 1 : 0;
  const auto step = [](auto& x, auto& u, const auto& h, auto& next) {
    using std::sin;
    next[1] = x[1] + h * (u[0] + u[1] - 4.0 * sin(x[0]) - 0.1 * x[1]);
    next[0] = x[0] + h * next[1];
  };
  StageBuilder swing(Euclidean(2), 2, np);
  if (options.free_time) {
    swing.SetDynamics(
        Autodiff(2, [step](auto&& x, auto&& u, auto&& p, auto&& next) {
          step(x, u, p[0] / double{kSteps}, next);
        }));
    swing.AddCost("time", Autodiff(1, [](auto&&, auto&&, auto&& p, auto&& out) {
                    out[0] = p[0] / double{kSteps};
                  }));
  } else {
    swing.SetDynamics(Autodiff(2, [step](auto&& x, auto&& u, auto&& next) {
      step(x, u, 1.5 / kSteps, next);
    }));
  }
  swing.AddResidual("effort",
                    Autodiff(2,
                             [](auto&&, auto&& u, auto&& out) {
                               out[0] = u[0];
                               out[1] = 2.0 * u[1];
                             }),
                    LeastSquares{.weight = 0.05});
  // An equality that curves, on states and controls.
  const auto share = [](auto&& x, auto&& u, auto&& out) {
    out[0] = u[1] - 0.2 * u[0] - 0.1 * x[0] * x[0];
  };
  swing.AddConstraint("share", Autodiff(1, share), Equal(0.0));
  if (options.redundant) {
    swing.AddConstraint("again",
                        Autodiff(1,
                                 [share](auto&& x, auto&& u, auto&& out) {
                                   share(x, u, out);
                                   out[0] *= -30.0;
                                 }),
                        Equal(0.0));
  }
  swing.SetControlBounds({.lower = -options.torque, .upper = options.torque});

  StageBuilder goal(Euclidean(2), 0, np);
  const double target = options.target;
  const auto there = [target](auto&& x, auto&&, auto&& out) {
    out[0] = x[0] - target;
    out[1] = x[1];
  };
  goal.AddConstraint("there", Autodiff(2, there), Equal(0.0));
  if (options.redundant) {
    goal.AddConstraint("again",
                       Autodiff(1,
                                [target](auto&& x, auto&&, auto&& out) {
                                  out[0] = 7.0 * (x[0] - target) - x[1];
                                }),
                       Equal(0.0));
  }

  OcpProblem problem(Eigen::Vector2d(0.0, 0.0));
  problem.AddStages(*swing.Build(), kSteps);
  problem.AddStages(*goal.Build(), 1);
  if (options.free_speed) problem.FreeInitialState({1});
  if (options.free_time) {
    problem.SetParameterBounds({.lower = 0.3, .upper = 4.0});
  }
  return problem;
}

struct Iterates final : Observer {
  std::vector<Eigen::VectorXd> x;
  Action OnIteration(const IterationView& view) override {
    x.push_back(*view.x);
    return Action::kContinue;
  }
};

struct Solution {
  SolveResult result;
  std::vector<Eigen::VectorXd> x;
};

Solution SolveIt(const Options& options, SolverConfig config,
                 const Subproblem& subproblem) {
  config.subproblem = subproblem;
  OcpProblem problem = Pendulum(options);
  Trajectory guess = problem.MakeTrajectory();
  if (options.free_time) guess.x.tail(1).setConstant(1.5);
  const auto iterates = std::make_shared<Iterates>();
  absl::StatusOr<Solver> solver = Solver::Create(std::move(problem), config);
  EXPECT_TRUE(solver.ok()) << solver.status();
  if (!solver.ok()) return {};
  solver->AddObserver(iterates);
  Solution run{.result = solver->Solve(guess)};
  run.x = iterates->x;
  return run;
}

struct Case {
  std::string name;
  SolverConfig config;
};
std::vector<Case> Methods() {
  return {{"InteriorPoint", presets::InteriorPoint()},
          {"PenalizedInteriorPoint", PenalizedInteriorPoint()},
          {"ProximalAl", presets::ProximalAl()}};
}

TEST(ControlProblemsTest, RiccatiAndSparseLdlGiveTheSameIterates) {
  // Most differ by less than 1e-10. With dependent rows and a penalty, roundoff
  // grows to 1e-5 along 40 iterations, and then shrinks again.
  const auto near = [](const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
    return (a - b).lpNorm<Eigen::Infinity>() <
           1e-5 * (1.0 + a.lpNorm<Eigen::Infinity>());
  };
  for (const Case& method : Methods()) {
    for (int bits = 0; bits < 8; ++bits) {
      const Options options{.free_time = (bits & 1) != 0,
                            .free_speed = (bits & 2) != 0,
                            .redundant = (bits & 4) != 0};
      SCOPED_TRACE(testing::Message()
                   << method.name << " free_time " << options.free_time
                   << " free_speed " << options.free_speed << " redundant "
                   << options.redundant);
      const Solution a = SolveIt(options, method.config, Riccati{});
      const Solution b =
          SolveIt(options, method.config, Ldl{LdlBackend::kMumps});
      EXPECT_EQ(a.result.status, SolveStatus::kConverged);
      EXPECT_EQ(b.result.status, SolveStatus::kConverged);
      ASSERT_EQ(a.x.size(), b.x.size());
      for (size_t i = 0; i < a.x.size(); ++i) {
        ASSERT_TRUE(near(a.x[i], b.x[i])) << "iterate " << i;
      }
    }
  }
}

// Nothing can reach the target, so restoration with hard dynamics gets stuck,
// and then restoration that relaxes them has to prove it.
TEST(ControlProblemsTest, UnreachableTargetsAreInfeasible) {
  const Options options{.torque = 0.5, .target = 3.0};
  const Solution run = SolveIt(options, presets::InteriorPoint(), Riccati{});
  EXPECT_EQ(run.result.status, SolveStatus::kLocallyInfeasible);
  EXPECT_GT(run.result.stats.restoration_iterations, 0);
}

// Even restoration that relaxes the dynamics must not move a state that is
// given.
TEST(ControlProblemsTest, RestorationKeepsTheInitialState) {
  for (const Case& method : {Case{"InteriorPoint", presets::InteriorPoint()},
                             Case{"FilterSqp", presets::FilterSqp()}}) {
    for (const double target : {3.0, 30.0}) {
      SCOPED_TRACE(testing::Message() << method.name << " target " << target);
      const Options options{.torque = 0.5, .target = target};
      const Solution run =
          SolveIt(options, method.config, method.config.subproblem);
      EXPECT_EQ(run.result.status, SolveStatus::kLocallyInfeasible);
      EXPECT_GT(run.result.stats.restoration_iterations, 0);
      double moved = 0.0;
      for (const Eigen::VectorXd& x : run.x) {
        moved = std::max(moved, x.head(2).lpNorm<Eigen::Infinity>());
      }
      EXPECT_LT(moved, 1e-9);
    }
  }
}

// A cart on a rail swings a pole up, from a guess that turns it at an even pace
// without force. The end is fixed by its bounds, which the rollout of Ddp
// cannot hold in every step. The limit on iterations fails if restoration of
// FilterSqp creeps along.
TEST(ControlProblemsTest, SwingsUpACartPole) {
  constexpr int kSteps = 80;
  const auto move = [](auto&& x, auto&& u, auto&& next) {
    using std::cos, std::sin;
    constexpr double kStep = 4.0 / kSteps;
    const auto s = sin(x[1]);
    const auto c = cos(x[1]);
    const auto a = (u[0] + 0.15 * s * x[3] * x[3] + 0.3 * 9.81 * s * c) /
                   (1.0 + 0.3 * s * s);
    next[2] = x[2] + kStep * a;
    next[3] = x[3] - kStep * 2.0 * (a * c + 9.81 * s);
    next[0] = x[0] + kStep * next[2];
    next[1] = x[1] + kStep * next[3];
  };
  StageBuilder swing(Euclidean(4), 1);
  swing.SetDynamics(Autodiff(4, move));
  swing.AddResidual(
      "effort",
      Autodiff(1, [](auto&&, auto&& u, auto&& out) { out[0] = u[0]; }),
      LeastSquares{});
  swing.SetControlBounds({.lower = -8.0, .upper = 8.0});
  Eigen::VectorXd limit = Eigen::VectorXd::Constant(4, kInfinity);
  limit[0] = 1.0;
  swing.SetStateBounds({.lower = -limit, .upper = limit});
  const Eigen::VectorXd upright = Eigen::Vector4d(0.0, std::numbers::pi, 0, 0);
  StageBuilder goal(Euclidean(4), 0);
  goal.SetStateBounds(Equal(upright));

  for (const Case& method :
       {Case{"Ddp", presets::Ddp()}, Case{"FilterSqp", presets::FilterSqp()}}) {
    SCOPED_TRACE(method.name);
    OcpProblem problem(Eigen::VectorXd::Zero(4));
    problem.AddStages(*swing.Build(), kSteps);
    problem.AddStages(*goal.Build(), 1);
    absl::StatusOr<Solver> solver =
        Solver::Create(std::move(problem), method.config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    Trajectory guess = solver->MakeTrajectory();
    for (Index k = 1; k <= kSteps; ++k) guess.state(k) = upright * k / kSteps;
    const SolveResult result = solver->Solve(guess);
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_LT((result.solution.state(kSteps) - upright).norm(), 1e-5);
    EXPECT_LT(result.stats.iterations, 100);
  }
}

}  // namespace
}  // namespace slop
