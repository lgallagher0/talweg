// The rollout, against steps that know nothing about stages, and whole solves.

#include "slop/algorithms/ddp/ddp.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "slop/linalg/backends.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/manifold.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/stage_builder.h"
#include "slop/riccati/riccati.h"
#include "slop/solver/newton.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace slop {
namespace {

// The textbook methods, with exact constraints.
SolverConfig Ddp() {
  SolverConfig config = presets::Ddp();
  config.equalities = Exact{};
  return config;
}
SolverConfig Ilqr() {
  SolverConfig config = Ddp();
  config.curvature = GaussNewton{};
  return config;
}
SolverConfig Fddp() {
  SolverConfig config = Ddp();
  config.step = NonlinearRollout{.close_gaps_gradually = true};
  return config;
}

struct Options {
  bool rotation = false;    // Of a body, beside the pendulum.
  bool free_start = false;  // The first speed.
  bool free_time = false;
  bool torque_limit = false;
  double largest_torque = 6.0;
  bool terminal = false;  // Reaches the target exactly.
  int steps = 20;
  double speed_unit = 1.0;   // Of the pendulum's speed.
  double torque_unit = 1.0;  // Of its control.
  bool costs = false;        // In place of residuals.
};

// Swings a pendulum towards the top. State: angle, speed and, if asked for, an
// orientation that one more control turns, along with the speed.
OcpProblem Swing(const Options& options) {
  const bool turns = options.rotation;
  const Index np = options.free_time ? 1 : 0;
  const Index nu = turns ? 2 : 1;
  const auto state =
      turns ? Product({Euclidean(2), UnitQuaternion()}) : Euclidean(2);
  const double su = options.torque_unit, sv = options.speed_unit;
  const double steps = options.steps;
  const auto move = [=](auto& x, auto& u, const auto& h, auto& next) {
    using std::sin;
    using std::sqrt;
    auto speed = sv * x[1] + h * (su * u[0] - 5.0 * sin(x[0]));
    next[1] = speed / sv;
    next[0] = x[0] + h * speed;
    if (!turns) return;
    // Times the quaternion (a, b, c, 1), normalized.
    auto a = 0.5 * h * speed;
    auto b = 0.5 * h * u[1];
    const double c = 0.02;
    auto qx = x[2] + x[5] * a + x[3] * c - x[4] * b;
    auto qy = x[3] + x[5] * b + x[4] * a - x[2] * c;
    auto qz = x[4] + x[5] * c + x[2] * b - x[3] * a;
    auto qw = x[5] - x[2] * a - x[3] * b - x[4] * c;
    auto norm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    next[2] = qx / norm;
    next[3] = qy / norm;
    next[4] = qz / norm;
    next[5] = qw / norm;
  };
  StageBuilder swing(state, nu, np);
  if (options.free_time) {
    swing.SetDynamics(Autodiff(state->point_size(),
                               [=](auto&& x, auto&& u, auto&& p, auto&& next) {
                                 move(x, u, p[0] / steps, next);
                               }));
    swing.AddResidual("time",
                      Autodiff(1, [=](auto&&, auto&&, auto&& p, auto&& out) {
                        out[0] = (p[0] - 1.0) / std::sqrt(steps);
                      }));
  } else {
    swing.SetDynamics(
        Autodiff(state->point_size(), [=](auto&& x, auto&& u, auto&& next) {
          move(x, u, 1.6 / steps, next);
        }));
  }
  if (options.costs) {
    swing.AddCost("effort", Autodiff(1, [=](auto&&, auto&& u, auto&& out) {
                    out[0] = 0.01 * su * u[0] * su * u[0];
                  }));
  } else {
    swing.AddResidual("effort",
                      Autodiff(nu,
                               [=](auto&&, auto&& u, auto&& out) {
                                 out[0] = su * u[0];
                                 if (turns) out[1] = u[1];
                               }),
                      LeastSquares{.weight = 0.02});
  }
  if (options.torque_limit) {
    const Eigen::VectorXd limit =
        Eigen::VectorXd::Constant(nu, options.largest_torque / su);
    swing.SetControlBounds({.lower = -limit, .upper = limit});
  }
  StageBuilder goal(state, 0, np);
  const auto top = [=](auto&& x, auto&&, auto&& out) {
    out[0] = x[0] - 2.5;
    out[1] = 0.3 * sv * x[1];
  };
  if (options.costs) {
    goal.AddCost("top", Autodiff(1, [=](auto&& x, auto&&, auto&& out) {
                   using std::cos;  // Curves down at the start.
                   out[0] = 20.0 * (1.0 - cos(x[0] - 2.5)) +
                            0.9 * sv * x[1] * sv * x[1];
                 }));
  } else if (options.terminal) {
    goal.AddConstraint("top", Autodiff(2, top), Equal(0.0));
  } else {
    goal.AddResidual("top", Autodiff(2, top), LeastSquares{.weight = 20.0});
  }
  if (turns) {
    // A cost, since residuals never get their exact second derivatives.
    goal.AddCost("facing", Autodiff(1, [](auto&& x, auto&&, auto&& out) {
                   out[0] = 0.5 * (x[2] * x[2] + x[3] * x[3] + x[4] * x[4]);
                 }));
  }
  Eigen::VectorXd start = Eigen::VectorXd::Zero(state->point_size());
  if (turns) start.tail(4) = Eigen::Vector4d(0.5, 0.5, -0.5, 0.5);
  start[0] = 0.2;
  OcpProblem problem(start);
  problem.AddStages(*swing.Build(), options.steps);
  problem.AddStages(*goal.Build(), 1);
  if (options.free_start) problem.FreeInitialState({1});
  return problem;
}

Trajectory Guess(const OcpProblem& problem, const Options& options) {
  Trajectory guess = problem.MakeTrajectory();
  for (Index k = 0; k + 1 < problem.num_stages(); ++k) {
    guess.control(k)[0] =
        std::sin(0.4 * static_cast<double>(k)) / options.torque_unit;
  }
  if (options.free_time) guess.parameters()[0] = 1.4;
  return guess;
}

std::vector<Options> Variants() {
  std::vector<Options> variants;
  for (int bits = 0; bits < 8; ++bits) {
    variants.push_back({.rotation = (bits & 1) != 0,
                        .free_start = (bits & 2) != 0,
                        .free_time = (bits & 4) != 0});
  }
  return variants;
}

testing::Message Name(const Options& o) {
  return testing::Message()
         << "rotation " << o.rotation << " free start " << o.free_start
         << " free time " << o.free_time << " ";
}

// Everything around one step from a point.
class RolloutTest : public ::testing::Test {
 protected:
  void Start(const Options& options, const SolverConfig& config, bool simulate,
             std::unique_ptr<KktSolver> kkt_solver) {
    config_ = config;
    OcpProblem problem = Swing(options);
    const Eigen::VectorXd guess = Guess(problem, options).x;
    evaluator_ = *MakeEvaluator(std::move(problem), {});
    evaluator_->StartSolve();
    formulation_ = std::make_unique<Formulation>(
        &evaluator_->info(), AssignTreatments(evaluator_->info(), config_),
        std::vector<std::unique_ptr<ConstraintHandler>>());
    kkt_solver_ = std::move(kkt_solver);
    KktSystem system;
    system.hessian = &evaluator_->hessian();
    system.jacobian = &evaluator_->derivatives().jacobian;
    system.Reset();
    ASSERT_TRUE(kkt_solver_->Analyze(system).ok());
    hessian_ = MakeHessianModel(config_, *evaluator_);
    step_solver_ = MakeKktStepSolver(config_, *evaluator_);
    rollout_ = MakeRollout({.close_gaps_gradually = !simulate});
    state_ = SolverState();
    state_.config = &config_;
    state_.evaluator = evaluator_.get();
    state_.kkt_solver = kkt_solver_.get();
    state_.stats = &stats_;
    state_.observers = &observers_;
    state_.ledger = &ledger_;
    state_.formulation = formulation_.get();
    state_.hessian_model = hessian_.get();
    state_.step_solver = step_solver_.get();
    state_.applier = rollout_.get();
    state_.Resize();
    Point& at = state_.current;
    at.iterate.x = guess;
    formulation_->PreparePoint(nullptr, &at.iterate);
    rollout_->PreparePoint(*evaluator_, &at.iterate);
    ASSERT_TRUE(evaluator_->EvaluateValues(at.iterate.x, &at.values));
    formulation_->Initialize(nullptr, at.values, &at.iterate);
    ASSERT_TRUE(evaluator_->EvaluateDerivatives(at.iterate.x));
    EstimateMultipliers(state_);
    at.measures = formulation_->Measure(at.iterate, at.values);
    ASSERT_EQ(step_solver_->Prepare(state_), StepStatus::kOk);
    ASSERT_EQ(step_solver_->Compute({}, state_, &state_.step), StepStatus::kOk);
  }

  // The change of x over alpha, as a step, after a rollout.
  Eigen::VectorXd Move(double alpha) {
    EXPECT_TRUE(EvaluateTrial(state_, state_.step, alpha, alpha));
    Eigen::VectorXd dx(evaluator_->info().num_steps);
    evaluator_->Difference(state_.current.iterate.x, state_.trial.iterate.x,
                           dx);
    return dx / alpha;
  }

  SolverConfig config_;
  SolveStats stats_;
  ObserverList observers_;
  TimeLedger ledger_;
  std::unique_ptr<Evaluator> evaluator_;
  std::unique_ptr<Formulation> formulation_;
  std::unique_ptr<KktSolver> kkt_solver_;
  std::unique_ptr<HessianModel> hessian_;
  std::unique_ptr<StepSolver> step_solver_;
  std::unique_ptr<StepApplier> rollout_;
  SolverState state_;
};

// For alpha -> 0 the rollout must leave along the step of Newton's method, or
// of Gauss-Newton, that a sparse LDL finds for the same problem.
TEST_F(RolloutTest, StartsAlongTheStepOfSparseLdl) {
  for (const SolverConfig& preset : {Ilqr(), Ddp()}) {
    for (const Options& options : Variants()) {
      for (const bool simulate : {true, false}) {
        SCOPED_TRACE(Name(options) << "exact " << (preset == Ddp())
                                   << " simulate " << simulate);
        Start(options, preset, simulate, *MakeLdl(LdlBackend::kMumps));
        const Eigen::VectorXd expected = state_.step.dx;
        const double shift = state_.step.shift;
        Start(options, preset, simulate, MakeRiccati());
        EXPECT_EQ(state_.step.shift, shift);
        const double size = expected.lpNorm<Eigen::Infinity>();
        EXPECT_LT((state_.step.dx - expected).lpNorm<Eigen::Infinity>(),
                  1e-8 * size);
        // First order: ten times shorter, ten times closer. With free time,
        // steps are long and the dynamics bend.
        const auto error = [&](double alpha) {
          return (Move(alpha) - expected).lpNorm<Eigen::Infinity>() / size;
        };
        const double coarse = error(1e-5);
        EXPECT_LT(coarse, 0.1);
        EXPECT_LT(error(1e-6), 0.12 * coarse + 1e-7);
        if (simulate) {
          EXPECT_LT(state_.current.measures.infeasibility, 1e-12);
        }
      }
    }
  }
}

TEST_F(RolloutTest, GapsShrinkByOneMinusAlpha) {
  for (const bool exact : {false, true}) {
    SolverConfig config = Fddp();
    if (!exact) config.curvature = GaussNewton{};
    for (const Options& options : Variants()) {
      SCOPED_TRACE(Name(options) << "exact " << exact);
      Start(options, config, false, MakeRiccati());
      const Eigen::VectorXd before = state_.current.values.rows;
      ASSERT_GT(before.lpNorm<Eigen::Infinity>(), 0.02);
      for (const double alpha : {1.0, 0.5, 0.125}) {
        Move(alpha);
        const Eigen::VectorXd& after = state_.trial.values.rows;
        // With exact Hessians and free time, one of these steps is so long
        // that the states overflow all accuracy.
        const double size =
            exact ? state_.trial.iterate.x.lpNorm<Eigen::Infinity>() : 1.0;
        EXPECT_LT((after - (1.0 - alpha) * before).lpNorm<Eigen::Infinity>(),
                  1e-13 * std::max(1.0, size));
      }
    }
  }
}

// The model must be the derivative of phi along the curved path.
TEST_F(RolloutTest, TheExpectedDecreaseIsRight) {
  for (const bool simulate : {true, false}) {
    for (const Options& options : Variants()) {
      SCOPED_TRACE(Name(options) << simulate);
      Start(options, Ddp(), simulate, MakeRiccati());
      const Measures now = state_.current.measures;
      const auto change = [&](double alpha) {
        Move(alpha);
        return state_.trial.measures.objective - now.objective;
      };
      const double h = 1e-7;
      const double slope = (change(h) - change(-h)) / (2.0 * h);
      EXPECT_NEAR(slope, state_.step.model.linear,
                  1e-5 * (1.0 + std::abs(slope)));
      Move(1e-3);
      EXPECT_NEAR(state_.trial.measures.infeasibility,
                  0.999 * now.infeasibility, 1e-11);
      EXPECT_LT(state_.step.model.infeasibility, 1e-9);
    }
  }
}

// ---- Whole solves ----

struct Trace final : Observer {
  std::vector<double> error;
  std::vector<Eigen::VectorXd> x;
  Action OnIteration(const IterationView& view) override {
    error.push_back(std::max(view.residuals.primal, view.residuals.dual));
    x.push_back(*view.x);
    return Action::kContinue;
  }
};

struct Outcome {
  SolveResult result;
  std::shared_ptr<Trace> trace = std::make_shared<Trace>();
};

Outcome Solve(const Options& options, const SolverConfig& config,
              const Trajectory* start = nullptr) {
  Outcome run;
  OcpProblem problem = Swing(options);
  const Trajectory guess = start != nullptr ? *start : Guess(problem, options);
  auto solver = Solver::Create(std::move(problem), config);
  EXPECT_TRUE(solver.ok()) << solver.status();
  if (!solver.ok()) return run;
  solver->AddObserver(run.trace);
  run.result = solver->Solve(guess);
  return run;
}

TEST(DdpSolveTest, UnconstrainedVariantsSolve) {
  for (const Options& options : Variants()) {
    SCOPED_TRACE(Name(options));
    for (const SolverConfig& config : {Ilqr(), Ddp(), Fddp()}) {
      const Outcome run = Solve(options, config);
      EXPECT_EQ(run.result.status, SolveStatus::kConverged);
      // One evaluation of the dynamics per rollout, plus one for the guess.
      EXPECT_LE(
          run.result.stats.evaluations.constraints,
          1 + run.result.stats.iterations + run.result.stats.rejected_steps);
    }
  }
}

TEST(DdpSolveTest, HandlingDoesNotMatterWithoutConstraints) {
  for (const Options& options : Variants()) {
    SCOPED_TRACE(Name(options));
    const SolveResult penalized = Solve(options, presets::Ddp()).result;
    const SolveResult exact = Solve(options, Ddp()).result;
    EXPECT_EQ(penalized.solution.x, exact.solution.x);
    EXPECT_EQ(penalized.gains, exact.gains);
    EXPECT_EQ(penalized.stats.factorizations, exact.stats.factorizations);
  }
}

// From the same point near a solution.
TEST(DdpSolveTest, ExactHessiansConvergeFasterNearTheSolution) {
  int total_ilqr = 0, total_ddp = 0;
  for (const Options& options : Variants()) {
    SCOPED_TRACE(Name(options));
    const Outcome solved = Solve(options, Ilqr());
    ASSERT_EQ(solved.result.status, SolveStatus::kConverged);
    Trajectory near = solved.result.solution;
    for (Index k = 0; k < options.steps; ++k) {
      near.control(k)[0] += 0.02 * std::sin(static_cast<double>(k));
    }
    const auto count = [&](SolverConfig config) {
      config.tolerances = {.primal = 1e-9, .dual = 1e-9};
      const Outcome run = Solve(options, config, &near);
      // Gauss-Newton can crawl for so long that it counts as stalled.
      EXPECT_TRUE(run.result.status == SolveStatus::kConverged ||
                  (config.curvature == Curvature(GaussNewton{}) &&
                   run.result.status == SolveStatus::kAcceptable));
      EXPECT_NEAR(run.result.objective, solved.result.objective, 1e-6);
      return run.result.stats.iterations;
    };
    const int ddp = count(Ddp());
    const int ilqr = count(Ilqr());
    EXPECT_LE(ddp, 4);
    EXPECT_LE(ddp, ilqr);
    total_ddp += ddp;
    total_ilqr += ilqr;
  }
  EXPECT_LE(10 * total_ddp, total_ilqr);  // 19 and 415.
}

TEST(DdpSolveTest, ConstrainedSwing) {
  for (const bool gradual : {false, true}) {
    for (Options options : Variants()) {
      options.torque_limit = options.terminal = true;
      SCOPED_TRACE(Name(options) << "gradual " << gradual);
      SolverConfig config = presets::Ddp();
      config.step = NonlinearRollout{.close_gaps_gradually = gradual};
      const Outcome run = Solve(options, config);
      EXPECT_EQ(run.result.status, SolveStatus::kConverged);
      // There are several local solutions, so start from this one.
      const Trajectory start(run.result.solution.x);
      const Outcome reference =
          Solve(options, presets::InteriorPoint(), &start);
      EXPECT_EQ(reference.result.status, SolveStatus::kConverged);
      EXPECT_NEAR(run.result.objective, reference.result.objective,
                  1e-4 * (1.0 + reference.result.objective));
    }
  }
}

// As in model predictive control: the state has moved a little since the last
// solve.
TEST(DdpSolveTest, WarmStartsFromTheLastSolution) {
  int cold = 0, warm = 0;
  for (Options options : Variants()) {
    SCOPED_TRACE(Name(options));
    options.torque_limit = options.terminal = true;
    OcpProblem problem = Swing(options);
    const Trajectory guess = Guess(problem, options);
    auto solver = Solver::Create(std::move(problem), presets::Ddp());
    ASSERT_TRUE(solver.ok()) << solver.status();
    const SolveResult last = solver->Solve(guess);
    ASSERT_EQ(last.status, SolveStatus::kConverged);
    EXPECT_LE(solver->Solve(last.solution).stats.iterations, 1);
    Eigen::VectorXd state = last.solution.x.head(options.rotation ? 6 : 2);
    state[0] += 0.01;
    ASSERT_TRUE(solver->SetInitialState(state).ok());
    const SolveResult next = solver->Solve(last.solution);
    EXPECT_EQ(next.status, SolveStatus::kConverged);
    cold += last.stats.iterations;
    warm += next.stats.iterations;
  }
  EXPECT_LT(2 * warm, cold);
}

// With little torque, the top is out of reach, unless the pendulum may start
// with any speed and take its time.
TEST(DdpSolveTest, TellsWhatIsOutOfReach) {
  for (const SolverConfig& config :
       {presets::Ddp(), presets::ProximalAl(), presets::InteriorPoint()}) {
    for (Options options : Variants()) {
      if (options.free_time != options.free_start) continue;
      SCOPED_TRACE(Name(options));
      options.torque_limit = options.terminal = true;
      options.largest_torque = 0.5;
      const SolveResult result = Solve(options, config).result;
      EXPECT_EQ(result.status, options.free_start
                                   ? SolveStatus::kConverged
                                   : SolveStatus::kLocallyInfeasible);
      if (!options.free_start) {
        EXPECT_LT(result.stats.iterations, 100);  // Not at the limit.
        EXPECT_NEAR(result.solution.x[0], 0.2, 1e-12);
      }
    }
  }
}

// The same with a target set by equal bounds, which have penalties of their
// own.
TEST(DdpSolveTest, TellsThatBoundsAreOutOfReach) {
  StageBuilder swing(Euclidean(2), 1), goal(Euclidean(2), 0);
  swing.SetDynamics(Autodiff(2, [](auto&& x, auto&& u, auto&& out) {
    using std::sin;
    out[1] = x[1] + 0.1 * (u[0] - 9.81 * sin(x[0]));
    out[0] = x[0] + 0.1 * out[1];
  }));
  swing.AddResidual("effort", Autodiff(1, [](auto&&, auto&& u, auto&& out) {
                      out[0] = u[0];
                    }));
  swing.SetControlBounds({.lower = -0.5, .upper = 0.5});
  goal.SetStateBounds(Equal(Eigen::Vector2d(1.0, 0.0)));
  OcpProblem problem(Eigen::VectorXd::Zero(2));
  problem.AddStages(*swing.Build(), 20);
  problem.AddStages(*goal.Build(), 1);
  auto solver = Solver::Create(std::move(problem), presets::Ddp());
  ASSERT_TRUE(solver.ok()) << solver.status();
  const SolveResult result = solver->Solve(solver->MakeTrajectory());
  EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible);
  EXPECT_LT(result.stats.iterations, 100);  // Not at the limit.
}

// A particle moved by an electric field, in the least time. Without the
// constraints, that time drops to its lower bound, where the goal is out of
// reach and the violation has a minimum.
TEST(DdpSolveTest, ShortestTimeIsNotInfeasible) {
  for (const SolverConfig& config :
       {presets::Ddp(), presets::ProximalAl(), presets::InteriorPoint()}) {
    SCOPED_TRACE(config.step.index());
    const int steps = 200;
    const auto ode = [](const auto& a, const auto& b, const auto& u, auto& da,
                        auto& db) {
      da = b * u - 0.75 * u * u;
      db = u - b;
    };
    StageBuilder move(Euclidean(2), 1, 1);
    move.SetDynamics(
        Autodiff(2, [=](auto&& x, auto&& u, auto&& p, auto&& next) {
          auto h = p[0] / static_cast<double>(steps);
          auto a = x[0] * 1.0, b = x[1] * 1.0;
          auto a1 = a, b1 = a, a2 = a, b2 = a, a3 = a, b3 = a, a4 = a, b4 = a;
          auto v = u[0] * 1.0;
          ode(a, b, v, a1, b1);
          ode(a, b + 0.5 * h * b1, v, a2, b2);
          ode(a, b + 0.5 * h * b2, v, a3, b3);
          ode(a, b + h * b3, v, a4, b4);
          next[0] = a + h / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
          next[1] = b + h / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4);
        }));
    move.SetControlBounds({.lower = Eigen::VectorXd::Constant(1, -1.0),
                           .upper = Eigen::VectorXd::Constant(1, 1.0)});
    StageBuilder goal(Euclidean(2), 0, 1);
    goal.AddCost("time", Autodiff(1, [](auto&&, auto&&, auto&& p, auto&& out) {
                   out[0] = p[0] * 1.0;
                 }));
    goal.AddConstraint("goal",
                       Autodiff(1, [](auto&& x, auto&&, auto&&,
                                      auto&& out) { out[0] = x[0] - 2.0; }),
                       Equal(0.0));
    OcpProblem problem(Eigen::Vector2d(1.0, 0.0));
    problem.AddStages(*move.Build(), steps);
    problem.AddStages(*goal.Build(), 1);
    problem.SetParameterBounds(
        {.lower = Eigen::VectorXd::Constant(1, 0.1),
         .upper = Eigen::VectorXd::Constant(1, kInfinity)});
    Trajectory guess = problem.MakeTrajectory();
    for (Index k = 0; k <= steps; ++k) {
      guess.state(k) << 1.0, 0.5;
      if (k < steps) guess.control(k)[0] = 0.5;
    }
    guess.parameters()[0] = 8.0;
    auto solver = Solver::Create(std::move(problem), config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    const SolveResult result = solver->Solve(guess);
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_NEAR(result.objective, 7.8115, 1e-3);
  }
}

// Fixed state: the second half of the horizon starts at a given angle.
TEST(DdpSolveTest, StatesFixedByTheirBounds) {
  const auto move = [](auto&& x, auto&& u, auto&& next) {
    using std::sin;
    next[1] = x[1] + 0.1 * (u[0] - sin(x[0]));
    next[0] = x[0] + 0.1 * next[1];
  };
  const auto effort = [](auto&&, auto&& u, auto&& out) { out[0] = u[0]; };
  StageBuilder free(Euclidean(2), 1), gate(Euclidean(2), 1);
  for (StageBuilder* stage : {&free, &gate}) {
    stage->SetDynamics(Autodiff(2, move));
    stage->AddResidual("effort", Autodiff(1, effort), LeastSquares{});
  }
  gate.SetStateBounds({.lower = Eigen::Vector2d(0.7, -kInfinity),
                       .upper = Eigen::Vector2d(0.7, kInfinity)});
  StageBuilder last(Euclidean(2), 0);
  last.AddResidual("rest",
                   Autodiff(2,
                            [](auto&& x, auto&&, auto&& out) {
                              out[0] = x[0];
                              out[1] = x[1];
                            }),
                   LeastSquares{});
  OcpProblem problem(Eigen::Vector2d::Zero());
  problem.AddStages(*free.Build(), 10);
  problem.AddStages(*gate.Build(), 1);
  problem.AddStages(*free.Build(), 10);
  problem.AddStages(*last.Build(), 1);
  const Trajectory guess = problem.MakeTrajectory();
  std::vector<double> objectives;
  for (const SolverConfig& config : {Ddp(), Fddp(), presets::InteriorPoint()}) {
    auto solver = Solver::Create(problem.Clone(), config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    const SolveResult result = solver->Solve(guess);
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_EQ(result.solution.x[30], 0.7);
    objectives.push_back(result.objective);
  }
  EXPECT_NEAR(objectives[0], objectives[2], 1e-6);
  EXPECT_NEAR(objectives[1], objectives[2], 1e-6);
}

// Other units for a state and a control, with matching typical sizes, must not
// change any decision.
TEST(DdpSolveTest, UnitsDoNotMatter) {
  // Powers of two, so that roundoff is the same too.
  const double speed = 1024.0, torque = 1.0 / 4096.0;
  for (SolverConfig config : {Ilqr(), Ddp(), Fddp()}) {
    const Outcome plain = Solve({}, config);
    UserScaling scaling;
    for (int k = 0; k <= 20; ++k) {
      scaling.variables.insert(scaling.variables.end(), {1.0, 1.0 / speed});
      if (k < 20) scaling.variables.push_back(1.0 / torque);
    }
    config.scaling = scaling;
    const Outcome scaled =
        Solve({.speed_unit = speed, .torque_unit = torque}, config);
    // The tolerance on the gradient does have units, so one of them may stop
    // earlier.
    const size_t common =
        std::min(plain.trace->x.size(), scaled.trace->x.size());
    EXPECT_GE(common, 6);
    for (size_t i = 0; i < common; ++i) {
      SCOPED_TRACE(testing::Message()
                   << "iterate " << i << " exact " << config.curvature.index());
      for (Index k = 0; k <= 20; ++k) {
        const auto a = plain.trace->x[i].segment(3 * k, k < 20 ? 3 : 2);
        const auto b = scaled.trace->x[i].segment(3 * k, k < 20 ? 3 : 2);
        EXPECT_NEAR(a[0], b[0], 1e-7);
        EXPECT_NEAR(a[1], b[1] * speed, 1e-7);
        if (k < 20) EXPECT_NEAR(a[2], b[2] * torque, 1e-6);
      }
    }
    EXPECT_NEAR(scaled.result.objective, plain.result.objective, 1e-9);
  }
}

// Without residuals there is no Gauss-Newton step. Projection takes the place
// of large shifts, whatever the units.
TEST(DdpSolveTest, ProjectsWithoutResiduals) {
  SolverConfig config = Ddp();
  const Outcome projected = Solve({.costs = true}, config);
  std::get<ExactHessian>(config.curvature).fall_back = HessianFallback::kShift;
  const Outcome shifted = Solve({.costs = true}, config);
  EXPECT_EQ(projected.result.status, SolveStatus::kConverged);
  EXPECT_EQ(shifted.result.status, SolveStatus::kConverged);
  EXPECT_LT(projected.result.stats.max_regularization,
            0.1 * shifted.result.stats.max_regularization);

  const double speed = 1024.0, torque = 1.0 / 4096.0;
  UserScaling scaling;
  for (int k = 0; k <= 20; ++k) {
    scaling.variables.insert(scaling.variables.end(), {1.0, 1.0 / speed});
    if (k < 20) scaling.variables.push_back(1.0 / torque);
  }
  config = Ddp();
  config.scaling = scaling;
  const Outcome scaled = Solve(
      {.speed_unit = speed, .torque_unit = torque, .costs = true}, config);
  EXPECT_NEAR(scaled.result.objective, projected.result.objective, 1e-8);
  EXPECT_NEAR(scaled.result.stats.max_regularization,
              projected.result.stats.max_regularization, 1e-12);
}

// x+ = x^2 + u from 10. Without control, the states after 9 steps overflow.
// After 8 steps they are finite, but the cost is not. Either way the solve
// starts from the states of the guess.
TEST(DdpSolveTest, StartsFromTheGuessIfTheRolloutHasNoCost) {
  for (const int steps : {9, 8}) {
    SCOPED_TRACE(steps);
    StageBuilder square(Euclidean(1), 1), last(Euclidean(1), 0);
    square.SetDynamics(Autodiff(1, [](auto&& x, auto&& u, auto&& next) {
      next[0] = x[0] * x[0] + u[0];
    }));
    square.AddResidual("effort", Autodiff(1, [](auto&&, auto&& u, auto&& out) {
                         out[0] = 0.01 * u[0];
                       }));
    last.AddResidual("one", Autodiff(1, [](auto&& x, auto&&, auto&& out) {
                       out[0] = x[0] - 1.0;
                     }));
    OcpProblem problem(Eigen::VectorXd::Constant(1, 10.0));
    problem.AddStages(*square.Build(), steps);
    problem.AddStages(*last.Build(), 1);
    auto solver = Solver::Create(std::move(problem), presets::Ddp());
    ASSERT_TRUE(solver.ok()) << solver.status();
    Trajectory guess = solver->MakeTrajectory();
    for (int k = 1; k <= steps; ++k) guess.state(k)[0] = 1.0;
    EXPECT_EQ(solver->Solve(guess).status, SolveStatus::kConverged);
  }
}

// x+ = x + x^3 + u explodes in a few steps from controls that are too large.
TEST(DdpSolveTest, DivergingRolloutsShortenTheStep) {
  StageBuilder cubic(Euclidean(1), 1);
  cubic.SetDynamics(Autodiff(1, [](auto&& x, auto&& u, auto&& next) {
    next[0] = x[0] + x[0] * x[0] * x[0] + u[0];
  }));
  cubic.AddResidual(
      "effort",
      Autodiff(1, [](auto&&, auto&& u, auto&& out) { out[0] = u[0]; }),
      LeastSquares{.weight = 1e-4});
  StageBuilder last(Euclidean(1), 0);
  last.AddResidual(
      "far",
      Autodiff(1, [](auto&& x, auto&&, auto&& out) { out[0] = x[0] - 20.0; }),
      LeastSquares{});
  OcpProblem problem(Eigen::VectorXd::Constant(1, 0.1));
  problem.AddStages(*cubic.Build(), 12);
  problem.AddStages(*last.Build(), 1);
  Trajectory wild = problem.MakeTrajectory();
  for (Index k = 0; k < 12; ++k) wild.control(k)[0] = 3.0;  // Overflows.
  for (const Trajectory& guess : {problem.MakeTrajectory(), wild}) {
    for (const SolverConfig& config : {Ilqr(), Ddp(), Fddp()}) {
      auto solver = Solver::Create(problem.Clone(), config);
      ASSERT_TRUE(solver.ok());
      const SolveResult result = solver->Solve(guess);
      EXPECT_TRUE(result.solution.x.allFinite());
      EXPECT_EQ(result.status, SolveStatus::kConverged);
      EXPECT_LT(result.objective, 1.0);
    }
  }
}

}  // namespace
}  // namespace slop
