#include "slop/solver/solver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/nlp_builder.h"
#include "slop/problem/quadratic_test_util.h"
#include "slop/problem/stage_builder.h"
#include "slop/problem/test_problems_test_util.h"
#include "slop/solver/check_config.h"
#include "slop/solver/presets.h"
#include "slop/solver/trace_recorder.h"

namespace slop {
namespace {

using Vector = Eigen::VectorXd;

// A problem from lambdas, with dense derivatives.
class TestNlp final : public Nlp {
 public:
  std::function<double(const ConstVectorRef&, VectorRef*)> f;
  std::function<void(const ConstVectorRef&, VectorRef, MatrixRef*)> c;
  std::function<void(const ConstVectorRef&, double, const ConstVectorRef&,
                     MatrixRef)>
      h;
  NlpStructure s;

  TestNlp(Index n, const Vector& equal_to) {
    s.num_variables = n;
    if (equal_to.size() > 0) {
      s.constraints.push_back(
          {.name = "c", .lower = equal_to, .upper = equal_to, .soft = {}});
    }
    s.hessian = DerivativeSource::kAnalytic;
  }
  const NlpStructure& structure() const override { return s; }
  double Objective(const ConstVectorRef& x, VectorRef* g) override {
    return f(x, g);
  }
  void Constraints(const ConstVectorRef& x, VectorRef v,
                   MatrixRef* j) override {
    if (c) c(x, v, j);
  }
  void LagrangianHessian(const ConstVectorRef& x, double w,
                         const ConstVectorRef& y, MatrixRef out) override {
    h(x, w, y, out);
  }
};

// min -x0 - x1 on the unit circle. Solution (1, 1) / sqrt(2), with multiplier
// 1 / sqrt(2).
std::unique_ptr<TestNlp> Circle() {
  auto p = std::make_unique<TestNlp>(2, Vector::Ones(1));
  p->f = [](const ConstVectorRef& x, VectorRef* g) {
    if (g != nullptr) g->setConstant(-1.0);
    return -x.sum();
  };
  p->c = [](const ConstVectorRef& x, VectorRef v, MatrixRef* j) {
    v[0] = x.squaredNorm();
    if (j != nullptr) j->dense() = 2.0 * x.transpose();
  };
  p->h = [](const ConstVectorRef&, double, const ConstVectorRef& y,
            MatrixRef h) {
    h(0, 0) = h(1, 1) = 2.0 * y[0];
    h(1, 0) = 0.0;
  };
  return p;
}

SolveResult SolveWith(std::unique_ptr<Nlp> problem, const SolverConfig& config,
                      const Vector& x) {
  absl::StatusOr<Solver> solver = Solver::Create(std::move(problem), config);
  EXPECT_TRUE(solver.ok()) << solver.status();
  if (!solver.ok()) return {};
  return solver->Solve(x);
}

TEST(SolverTest, SolvesAnUnconstrainedProblem) {
  auto rosenbrock = std::make_unique<DiskRosenbrock>();
  rosenbrock->mutable_structure().constraints[0].upper[0] = kInfinity;
  const SolveResult result = SolveWith(std::move(rosenbrock), presets::Newton(),
                                       Eigen::Vector2d(-1.2, 1.0));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR((result.solution.x - Vector::Ones(2)).norm(), 0.0, 1e-6);
  EXPECT_LT(result.stats.iterations, 30);
}

TEST(SolverTest, SolvesAnEqualityConstrainedProblem) {
  const SolveResult result =
      SolveWith(Circle(), presets::Newton(), Eigen::Vector2d(0.3, 2.0));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.x[0], std::sqrt(0.5), 1e-6);
  EXPECT_NEAR(result.solution.lambda[0], std::sqrt(0.5), 1e-6);
  EXPECT_NEAR(result.objective, -std::sqrt(2.0), 1e-6);
  EXPECT_EQ(result.solution.z, Vector::Zero(2));
  EXPECT_EQ(result.config.subproblem, Subproblem(Ldl{LdlBackend::kDense}));
}

// Near (1, 0), full steps raise both the objective and the violation: the
// Maratos effect.
TEST(SolverTest, CorrectionsKeepFullStepsNearASolution) {
  auto maratos = [] {
    auto p = Circle();
    p->f = [](const ConstVectorRef& x, VectorRef* g) {
      if (g != nullptr) *g << 40.0 * x[0] - 1.0, 40.0 * x[1];
      return 20.0 * (x.squaredNorm() - 1.0) - x[0];
    };
    p->h = [](const ConstVectorRef&, double w, const ConstVectorRef& y,
              MatrixRef h) {
      h(0, 0) = h(1, 1) = 40.0 * w + 2.0 * y[0];
      h(1, 0) = 0.0;
    };
    return p;
  };
  const Eigen::Vector2d start(std::cos(0.1), std::sin(0.1));
  SolveResult result = SolveWith(maratos(), presets::Newton(), start);
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.x[0], 1.0, 1e-6);
  EXPECT_LE(result.stats.iterations, 8);
  EXPECT_GT(result.stats.corrections, 0);
}

// The Hessian is indefinite at the start, so Newton's direction goes uphill.
TEST(SolverTest, ShiftsAnIndefiniteHessian) {
  auto p = std::make_unique<TestNlp>(1, Vector());
  p->f = [](const ConstVectorRef& x, VectorRef* g) {
    if (g != nullptr) (*g)[0] = -std::sin(x[0]);
    return std::cos(x[0]);
  };
  p->h = [](const ConstVectorRef& x, double w, const ConstVectorRef&,
            MatrixRef h) { h(0, 0) = -w * std::cos(x[0]); };
  const SolveResult result =
      SolveWith(std::move(p), presets::Newton(), Vector::Constant(1, 0.5));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.objective, -1.0, 1e-9);
  EXPECT_GT(result.stats.max_regularization, 0.0);
}

TEST(SolverTest, EqualSolvesTakeEqualPaths) {
  auto p = std::make_unique<TestNlp>(1, Vector());
  p->f = [](const ConstVectorRef& x, VectorRef* g) {
    if (g != nullptr) (*g)[0] = -std::sin(x[0]);
    return std::cos(x[0]);
  };
  p->h = [](const ConstVectorRef& x, double w, const ConstVectorRef&,
            MatrixRef h) { h(0, 0) = -w * std::cos(x[0]); };
  auto solver = *Solver::Create(std::move(p), presets::Newton());
  const SolveResult first = solver.Solve(Vector::Constant(1, 0.5));
  const SolveResult second = solver.Solve(Vector::Constant(1, 0.5));
  EXPECT_GT(first.stats.max_regularization, 0.0);
  EXPECT_EQ(second.stats.factorizations, first.stats.factorizations);
  EXPECT_EQ(second.stats.max_regularization, first.stats.max_regularization);
  EXPECT_EQ(second.solution.x, first.solution.x);
}

// The same row twice.
TEST(SolverTest, SurvivesDependentConstraints) {
  auto p = Circle();
  p->s.constraints[0].lower = p->s.constraints[0].upper = Vector::Ones(2);
  p->c = [](const ConstVectorRef& x, VectorRef v, MatrixRef* j) {
    v.setConstant(x.squaredNorm());
    if (j != nullptr) j->dense().rowwise() = 2.0 * x.transpose();
  };
  p->h = [](const ConstVectorRef&, double, const ConstVectorRef& y,
            MatrixRef h) {
    h(0, 0) = h(1, 1) = 2.0 * y.sum();
    h(1, 0) = 0.0;
  };
  const SolveResult result =
      SolveWith(std::move(p), presets::Newton(), Eigen::Vector2d(0.3, 2.0));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.lambda.sum(), std::sqrt(0.5), 1e-6);
}

TEST(SolverTest, ReportsTheMultiplierOfAFixedVariable) {
  auto p = std::make_unique<TestNlp>(2, Vector());
  p->f = [](const ConstVectorRef& x, VectorRef* g) {
    if (g != nullptr) *g = 2.0 * x;
    return x.squaredNorm();
  };
  p->h = [](const ConstVectorRef&, double w, const ConstVectorRef&,
            MatrixRef h) { h(0, 0) = h(1, 1) = 2.0 * w; };
  p->s.x_lower = Eigen::Vector2d(3.0, -kInfinity);
  p->s.x_upper = Eigen::Vector2d(3.0, kInfinity);
  const SolveResult result =
      SolveWith(std::move(p), presets::Newton(), Eigen::Vector2d(0.0, 1.0));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_EQ(result.solution.x[0], 3.0);
  EXPECT_NEAR(result.solution.x[1], 0.0, 1e-8);
  EXPECT_NEAR(result.solution.z[0], -6.0, 1e-8);
}

TEST(SolverTest, RejectsAConfigThatCannotWork) {
  const auto solver =
      Solver::Create(std::make_unique<Hs071>(), presets::Newton());
  EXPECT_EQ(solver.status().code(), absl::StatusCode::kInvalidArgument);
  // It has no stages to roll out.
  EXPECT_EQ(Solver::Create(Circle(), presets::Ddp()).status().code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(SolverTest, AGuessOfTheWrongSizeFails) {
  EXPECT_EQ(SolveWith(Circle(), presets::Newton(), Vector::Ones(3)).status,
            SolveStatus::kNumericalFailure);
}

// ---- Scaling, units and warm starts ----

// Circle() in other units, chosen so that gradient scaling acts on both
// functions: f in millionths, c in thousandths.
std::unique_ptr<TestNlp> CircleInSmallUnits() {
  auto p = Circle();
  p->f = [](const ConstVectorRef& x, VectorRef* g) {
    if (g != nullptr) g->setConstant(-1e6);
    return -1e6 * x.sum();
  };
  p->c = [](const ConstVectorRef& x, VectorRef v, MatrixRef* j) {
    v[0] = 1e3 * x.squaredNorm();
    if (j != nullptr) j->dense() = 2e3 * x.transpose();
  };
  p->h = [](const ConstVectorRef&, double, const ConstVectorRef& y,
            MatrixRef h) {
    h(0, 0) = h(1, 1) = 2e3 * y[0];
    h(1, 0) = 0.0;
  };
  p->s.constraints[0].lower *= 1e3;
  p->s.constraints[0].upper *= 1e3;
  return p;
}

TEST(SolverTest, ResultsAreInTheUsersUnitsWhateverTheScaling) {
  for (const Scaling& scaling :
       {Scaling(NoScaling{}), Scaling(GradientScaling{}),
        Scaling(UserScaling{.objective = 1e6, .constraints = {{"c", 1e3}}})}) {
    SolverConfig config = presets::Newton();
    config.scaling = scaling;
    config.tolerances.dual_cap = 1e3;
    const SolveResult result =
        SolveWith(CircleInSmallUnits(), config, Eigen::Vector2d(0.3, 2.0));
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_NEAR(result.objective, -1e6 * std::sqrt(2.0), 1.0);
    EXPECT_NEAR(result.solution.lambda[0], 1e3 * std::sqrt(0.5), 1e-2);
    // As tested means in the user's units too.
    const Vector& x = result.solution.x;
    EXPECT_NEAR(result.residuals.primal, std::abs(1e3 * x.squaredNorm() - 1e3),
                1e-9);
    EXPECT_NEAR(result.residuals.scale,
                std::max(1.0, result.solution.lambda[0] / 100.0), 1e-9);
  }
}

TEST(SolverTest, TheObjectiveIncludesSoftPenalties) {
  // The best x is 1.5 for both, halfway between what each term wants.
  const std::pair<Penalty, double> examples[] = {{L1Penalty{0.5}, 0.375},
                                                 {L2Penalty{1.0}, 0.25}};
  for (const auto& [soft, best] : examples) {
    NlpBuilder builder(1);
    builder.AddResidual(
        "r", 1, [](const ConstVectorRef& x, VectorRef r) { r[0] = x[0] - 2.0; },
        FiniteDifference{});
    builder.AddConstraint(
        "c", 1, [](const ConstVectorRef& x, VectorRef c) { c[0] = x[0]; },
        FiniteDifference{}, {.upper = 1.0}, soft);
    builder.SetHessian(FiniteDifference{});
    for (SolverConfig config :
         {presets::InteriorPoint(), presets::ProximalAl(),
          presets::LevenbergMarquardt(), presets::FilterSqp()}) {
      config.scaling =
          UserScaling{.objective = 10.0, .constraints = {{"c", 5.0}}};
      auto problem = builder.Build();
      if (!CheckConfig(*problem, config).empty()) continue;  // L2 in SQP.
      auto solver = Solver::Create(std::move(problem), config);
      ASSERT_TRUE(solver.ok()) << solver.status();
      const auto trace = std::make_shared<TraceRecorder>();
      solver->AddObserver(trace);
      const SolveResult result = solver->Solve(Vector::Zero(1));
      ASSERT_EQ(result.status, SolveStatus::kConverged) << ToText(config);
      EXPECT_NEAR(result.objective, best, 1e-5) << ToText(config);
      EXPECT_EQ(result.objective, trace->rows().back().view.objective);
    }
  }
}

// min x^2 / 2 - 10 x with a price on |x|, which stops short of 0 or not.
TEST(SolverTest, SoftL1Equalities) {
  for (const auto& [weight, best] : {std::pair(1.0, 9.0), {20.0, 0.0}}) {
    for (const SolverConfig& config :
         {presets::Newton(), presets::InteriorPoint(), presets::ProximalAl(),
          presets::FilterSqp()}) {
      auto problem = std::make_unique<QuadraticNlp>(1);
      problem->Q(0, 0) = 1.0;
      problem->q[0] = -10.0;
      problem->AddRow(Vector::Ones(1), 0.0, 0.0, 0.0, L1Penalty{weight});
      auto solver = Solver::Create(std::move(problem), config);
      ASSERT_TRUE(solver.ok()) << solver.status();
      const SolveResult result = solver->Solve(Vector::Constant(1, 1.0));
      EXPECT_EQ(result.status, SolveStatus::kConverged) << ToText(config);
      EXPECT_NEAR(result.solution.x[0], best, 1e-5) << ToText(config);
    }
  }
}

TEST(SolverTest, AWarmStartReusesMultipliers) {
  SolverConfig config = presets::Newton();
  config.scaling = GradientScaling{};
  auto solver = *Solver::Create(CircleInSmallUnits(), config);
  const SolveResult first = solver.Solve(Eigen::Vector2d(0.3, 2.0));
  ASSERT_EQ(first.status, SolveStatus::kConverged);
  const SolveResult second = solver.Solve(first.solution);
  EXPECT_EQ(second.status, SolveStatus::kConverged);
  EXPECT_EQ(second.stats.iterations, 0);
  EXPECT_NEAR(second.solution.lambda[0], first.solution.lambda[0], 1e-9);
  // A new cold start is not affected by earlier solves.
  const SolveResult third = solver.Solve(Eigen::Vector2d(0.3, 2.0));
  EXPECT_EQ(third.stats.iterations, first.stats.iterations);
  EXPECT_EQ(third.solution.x, first.solution.x);
}

// At the solution, the estimated multiplier is already right.
TEST(SolverTest, EstimatesMultipliersAtTheStart) {
  const SolveResult result = SolveWith(Circle(), presets::Newton(),
                                       Vector::Constant(2, std::sqrt(0.5)));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_EQ(result.stats.iterations, 0);
}

// ---- Ends other than convergence ----

std::unique_ptr<TestNlp> OneVariable(std::function<double(double)> f,
                                     std::function<double(double)> slope,
                                     std::function<double(double)> curvature) {
  auto p = std::make_unique<TestNlp>(1, Vector());
  p->f = [f, slope](const ConstVectorRef& x, VectorRef* g) {
    if (g != nullptr) (*g)[0] = slope(x[0]);
    return f(x[0]);
  };
  p->h = [curvature](const ConstVectorRef& x, double w, const ConstVectorRef&,
                     MatrixRef h) { h(0, 0) = w * curvature(x[0]); };
  return p;
}

TEST(SolverTest, NoticesThatAProblemIsUnbounded) {
  const SolveResult result =
      SolveWith(OneVariable([](double x) { return -x * x * x; },
                            [](double x) { return -3.0 * x * x; },
                            [](double x) { return -6.0 * x; }),
                presets::Newton(), Vector::Ones(1));
  EXPECT_EQ(result.status, SolveStatus::kUnbounded);
}

TEST(SolverTest, SqpNoticesThatALinearObjectiveIsUnbounded) {
  // The step limit must not keep it from getting there.
  const SolveResult result =
      SolveWith(OneVariable([](double x) { return -x; },
                            [](double) { return -1.0; },
                            [](double) { return 0.0; }),
                presets::FilterSqp(), Vector::Ones(1));
  EXPECT_EQ(result.status, SolveStatus::kUnbounded);
}

TEST(SolverTest, ASoftPenaltyCanBoundTheObjective) {
  // Without the penalty it is below any limit at the first step.
  NlpBuilder builder(1);
  builder.SetObjective([](const ConstVectorRef& x) { return -1e12 * x[0]; },
                       FiniteDifference{});
  builder.AddConstraint(
      "c", 1, [](const ConstVectorRef& x, VectorRef c) { c[0] = x[0]; },
      FiniteDifference{}, {.upper = 0.0}, L1Penalty{2e12});
  builder.SetHessian(FiniteDifference{});
  SolverConfig config = presets::ProximalAl();
  config.scaling = NoScaling{};
  auto solver = Solver::Create(builder.Build(), config);
  ASSERT_TRUE(solver.ok()) << solver.status();
  EXPECT_NE(solver->Solve(Vector::Zero(1)).status, SolveStatus::kUnbounded);
}

TEST(SolverTest, NoticesThatConstraintsContradictEachOther) {
  auto p = Circle();
  p->c = [](const ConstVectorRef& x, VectorRef v, MatrixRef* j) {
    v[0] = -x.squaredNorm();  // Never 1.
    if (j != nullptr) j->dense() = -2.0 * x.transpose();
  };
  p->f = [](const ConstVectorRef&, VectorRef* g) {
    if (g != nullptr) g->setZero();
    return 0.0;
  };
  p->h = [](const ConstVectorRef&, double, const ConstVectorRef& y,
            MatrixRef h) {
    h(0, 0) = h(1, 1) = -2.0 * y[0];
    h(1, 0) = 0.0;
  };
  const SolveResult result =
      SolveWith(std::move(p), presets::Newton(), Vector::Zero(2));
  EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible);
  EXPECT_LE(result.stats.iterations, 40);
}

// Noise keeps the gradient above the tolerance.
TEST(SolverTest, AcceptsAStalledPoint) {
  SolverConfig config = presets::Newton();
  config.tolerances.dual = 1e-6;
  int calls = 0;
  const auto noise = [&calls] { return ++calls % 2 == 0 ? 2e-5 : -2e-5; };
  const SolveResult result =
      SolveWith(OneVariable([](double x) { return 0.5 * x * x; },
                            [noise](double x) { return x + noise(); },
                            [](double) { return 1.0; }),
                config, Vector::Ones(1));
  EXPECT_EQ(result.status, SolveStatus::kAcceptable);
  EXPECT_LT(result.stats.iterations, 40);
  EXPECT_NEAR(result.solution.x[0], 0.0, 1e-4);
}

TEST(SolverTest, KeepsItsLimits) {
  SolverConfig config = presets::Newton();
  config.max_iterations = 2;
  SolveResult result = SolveWith(Circle(), config, Eigen::Vector2d(0.3, 2.0));
  EXPECT_EQ(result.status, SolveStatus::kMaxIterations);
  EXPECT_EQ(result.stats.iterations, 2);
  config.max_iterations = 100;
  config.max_seconds = 0.0;
  result = SolveWith(Circle(), config, Eigen::Vector2d(0.3, 2.0));
  EXPECT_EQ(result.status, SolveStatus::kTimeLimit);
}

TEST(SolverTest, ShortensStepsToUndefinedPoints) {
  // x - log(x), whose full Newton step from 3 leaves the domain.
  const SolveResult result =
      SolveWith(OneVariable([](double x) { return x - std::log(x); },
                            [](double x) { return 1.0 - 1.0 / x; },
                            [](double x) { return 1.0 / (x * x); }),
                presets::Newton(), Vector::Constant(1, 3.0));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.x[0], 1.0, 1e-6);
  EXPECT_GT(result.stats.rejected_steps, 0);
}

// The full step from 1 leads to about -0.7, where f is defined and lower, but
// its derivative is not defined.
TEST(SolverTest, ShortensStepsToPointsWithoutDerivatives) {
  for (SolverConfig config :
       {presets::Newton(), presets::LevenbergMarquardt()}) {
    config.curvature = ExactHessian{};
    const SolveResult result =
        SolveWith(OneVariable(
                      [](double x) {
                        return x < 0.5 ? 0.0 : 0.5 * (x - 0.5) * (x - 0.5);
                      },
                      [](double x) {
                        return x < 0.4 ? std::nan("") : std::max(0.0, x - 0.5);
                      },
                      [](double) { return 0.3; }),
                  config, Vector::Ones(1));
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_GE(result.solution.x[0], 0.4);
    EXPECT_GT(result.stats.rejected_steps, 0);
  }
}

TEST(SolverTest, AnUndefinedStartFails) {
  EXPECT_EQ(SolveWith(OneVariable([](double x) { return std::log(x); },
                                  [](double x) { return 1.0 / x; },
                                  [](double x) { return -1.0 / (x * x); }),
                      presets::Newton(), Vector::Constant(1, -1.0))
                .status,
            SolveStatus::kNumericalFailure);
}

// Undefined at every new point after some number of calls, so that steps fail
// at any moment, also right after an update of the multipliers.
TEST(SolverTest, ResidualsBelongToTheReturnedMultipliers) {
  SolverConfig config = presets::ProximalAl();
  config.mechanism = LevenbergMarquardt{};
  config.inequalities = AugmentedLagrangian{.initial_penalty = 1.0};
  int failures = 0;
  for (int limit = 1; limit < 40; ++limit) {
    int calls = 0;
    auto p = std::make_unique<TestNlp>(1, Vector());
    p->s.x_lower = Vector::Ones(1);
    p->f = [&](const ConstVectorRef& x, VectorRef* g) {
      if (g != nullptr) *g = x;
      return ++calls > limit ? std::nan("") : 0.5 * x[0] * x[0];
    };
    p->h = [](const ConstVectorRef&, double scale, const ConstVectorRef&,
              MatrixRef h) { h(0, 0) = scale; };
    const SolveResult result = SolveWith(std::move(p), config, Vector::Zero(1));
    if (!std::isfinite(result.residuals.dual)) continue;
    failures += result.status != SolveStatus::kConverged;
    EXPECT_NEAR(result.residuals.dual,
                std::abs(result.solution.x[0] + result.solution.z[0]), 1e-12)
        << "limit " << limit;
  }
  EXPECT_GT(failures, 3);
}

// A result can be read by stage, whatever the guess was.
TEST(SolverTest, ASolutionFromAPlainVectorHasStages) {
  StageBuilder running(Euclidean(1), 1), last(Euclidean(1), 0);
  running.SetDynamics(Autodiff(
      1, [](auto&& x, auto&& u, auto&& next) { next[0] = x[0] + u[0]; }));
  running.AddResidual("effort", Autodiff(1, [](auto&&, auto&& u, auto&& out) {
                        out[0] = u[0];
                      }));
  last.AddResidual(
      "goal", Autodiff(1, [](auto&& x, auto&&, auto&& out) { out[0] = x[0]; }));
  OcpProblem problem(Vector::Ones(1));
  problem.AddStages(*running.Build(), 2);
  problem.AddStages(*last.Build(), 1);
  auto solver = Solver::Create(std::move(problem), presets::InteriorPoint());
  ASSERT_TRUE(solver.ok()) << solver.status();
  SolveResult result;
  result.solution.x = Vector::Zero(5);
  solver->Solve(result.solution, &result);
  ASSERT_EQ(result.status, SolveStatus::kConverged);
  ASSERT_EQ(result.solution.num_stages(), 3);
  EXPECT_NEAR(result.solution.control(0)[0], -1.0 / 3.0, 1e-6);
}

// ---- Statistics and observers ----

// The price of x pulls it over the hump of the cubic, from where the violation
// cannot shrink. The solve then starts again from its guess.
TEST(SolverTest, StatisticsIncludeWhatWasBeforeARestart) {
  NlpBuilder builder;
  const BlockId x = builder.AddVariables(1);
  builder.AddObjective(
      "pull", Autodiff(1, [](auto&& x, auto&& out) { out[0] = -200.0 * x[0]; }),
      {x});
  builder.AddConstraint("cubic",
                        Autodiff(1,
                                 [](auto&& x, auto&& out) {
                                   out[0] =
                                       x[0] * x[0] * x[0] - 3.0 * x[0] + 3.0;
                                 }),
                        Equal(0.0), {x});
  SolverConfig config = presets::ProximalAl();
  config.equalities = AugmentedLagrangian{.initial_penalty = 10.0};
  auto solver = Solver::Create(builder.Build(), config);
  ASSERT_TRUE(solver.ok()) << solver.status();
  const SolveResult result = solver->Solve(Vector::Constant(1, -1.9));
  ASSERT_EQ(result.status, SolveStatus::kConverged);
  // Every accepted step ends with a Jacobian at the new point.
  EXPECT_GE(result.stats.evaluations.jacobian, result.stats.iterations);
}

TEST(SolverTest, StatisticsAddUp) {
  auto problem = std::make_unique<DiskRosenbrock>();
  problem->mutable_structure().constraints[0].lower[0] = 2.0;
  auto solver = *Solver::Create(std::move(problem), presets::Newton());
  auto trace = std::make_shared<TraceRecorder>();
  solver.AddObserver(trace);
  const auto start = std::chrono::steady_clock::now();
  const SolveResult result = solver.Solve(Eigen::Vector2d(-1.2, 1.0));
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  ASSERT_EQ(result.status, SolveStatus::kConverged);
  const SolveStats& s = result.stats;
  EXPECT_EQ(s.evaluations.hessian, s.iterations);
  EXPECT_EQ(s.evaluations.gradient, s.iterations + 1);
  // The start, one accepted trial per iteration, and the rejected ones.
  EXPECT_EQ(s.evaluations.objective, 1 + s.iterations + s.rejected_steps);
  EXPECT_GE(s.factorizations, s.iterations + 1);
  EXPECT_GE(s.linear_solves, s.factorizations);
  const Timings& t = s.seconds;
  for (const double part : {t.setup, t.evaluation, t.linear_algebra, t.other}) {
    EXPECT_GT(part, 0.0);
  }
  EXPECT_LE(t.total(), seconds + 1e-9);  // The parts are rounded.
  EXPECT_GT(t.total(), 0.5 * seconds);

  // The trace tells the same story.
  const auto& rows = trace->rows();
  ASSERT_EQ(rows.size(), s.iterations + 1);
  int trials = 0, rejected = 0, corrections = 0;
  for (size_t k = 0; k < rows.size(); ++k) {
    EXPECT_EQ(rows[k].view.iteration, k);
    trials += rows[k].view.trials;
    rejected += rows[k].undefined + rows[k].insufficient_decrease;
    corrections += rows[k].corrections;
  }
  EXPECT_EQ(trials + 1, s.evaluations.objective);
  EXPECT_EQ(rejected, s.rejected_steps);
  EXPECT_EQ(corrections, s.corrections);
  EXPECT_EQ(rows.back().view.objective, result.objective);
  EXPECT_EQ(rows.back().view.residuals.dual, result.residuals.dual);
  EXPECT_GT(rows.back().view.nu, 0.0);

  const std::string csv = trace->ToCsv();
  EXPECT_THAT(csv, ::testing::StartsWith("iteration,in_restoration,objective"));
  EXPECT_EQ(std::count(csv.begin(), csv.end(), '\n'), rows.size() + 1);
  EXPECT_EQ(std::count(csv.begin(), csv.end(), ',') % (rows.size() + 1), 0);
}

class Recorder final : public Observer {
 public:
  explicit Recorder(Interest interest) : interest_(interest) {}
  Interest interest() const override { return interest_; }
  Action OnIteration(const IterationView& view) override {
    ++iterations;
    // The user's object is at the point of the view.
    EXPECT_EQ(
        static_cast<const DiskRosenbrock*>(view.nlp)->structure().num_variables,
        view.x->size());
    return view.iteration == stop_at ? Action::kStop : Action::kContinue;
  }
  void OnTrial(const TrialView&) override { ++trials; }
  void OnSubproblem(const SubproblemView& view) override {
    ++subproblems;
    EXPECT_EQ(view.rhs->size(), view.kkt->num_steps() + view.kkt->num_rows());
  }

  int iterations = 0, trials = 0, subproblems = 0;
  int stop_at = -1;

 private:
  Interest interest_;
};

TEST(SolverTest, ObserversGetWhatTheyAskForAndCanStop) {
  auto problem = std::make_unique<DiskRosenbrock>();
  problem->mutable_structure().constraints[0].upper[0] = kInfinity;
  auto solver = *Solver::Create(std::move(problem), presets::Newton());
  auto all = std::make_shared<Recorder>(
      Interest::kIterations | Interest::kTrials | Interest::kSubproblems);
  auto none = std::make_shared<Recorder>(Interest::kNone);
  solver.AddObserver(all);
  solver.AddObserver(none);
  const SolveResult result = solver.Solve(Eigen::Vector2d(-1.2, 1.0));
  EXPECT_EQ(all->iterations, result.stats.iterations + 1);
  EXPECT_EQ(all->trials + 1, result.stats.evaluations.objective);
  EXPECT_GE(all->subproblems, result.stats.iterations);
  EXPECT_EQ(none->iterations + none->trials + none->subproblems, 0);

  all->stop_at = 3;
  const SolveResult stopped = solver.Solve(Eigen::Vector2d(-1.2, 1.0));
  EXPECT_EQ(stopped.status, SolveStatus::kStopped);
  EXPECT_EQ(stopped.stats.iterations, 3);
  EXPECT_NE(stopped.solution.x, result.solution.x);

  const int seen = all->iterations;
  solver.RemoveObserver(all.get());
  EXPECT_EQ(solver.Solve(solver.MakeTrajectory()).status,
            SolveStatus::kConverged);
  EXPECT_EQ(all->iterations, seen);
}

// An arm of length 1 reaches for (4, 0), which stays 3 away. The Gauss-Newton
// Hessian is 1, the exact one 4 cos(q).
std::unique_ptr<Nlp> OutOfReach() {
  NlpBuilder builder;
  const BlockId q = builder.AddVariables(1);
  builder.AddResidual("reach",
                      Autodiff(2,
                               [](auto&& q, auto&& out) {
                                 using std::cos;
                                 using std::sin;
                                 out[0] = cos(q[0]) - 4.0;
                                 out[1] = sin(q[0]);
                               }),
                      LeastSquares{}, {q});
  return builder.Build();
}

// The Gauss-Newton step for (5 + x^2 / 2)^2 / 2 is about -5 / x, ever longer
// close to x = 0, and shortening it holds up y as well. Without rows a
// relaxation cannot help, but a shift can.
TEST(SolverTest, NearlySingularGaussNewtonGetsAShift) {
  NlpBuilder builder;
  builder.AddResidual("bowl",
                      Autodiff(2,
                               [](auto&& x, auto&& out) {
                                 out[0] = 5.0 + 0.5 * x[0] * x[0];
                                 out[1] = x[1] - 1.0;
                               }),
                      LeastSquares{}, {builder.AddVariables(2)});
  SolverConfig config = presets::InteriorPoint();
  config.curvature = GaussNewton{};
  auto solver = Solver::Create(builder.Build(), config);
  ASSERT_TRUE(solver.ok()) << solver.status();
  const SolveResult result = solver->Solve(Eigen::Vector2d(0.01, 0.0));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.x[0], 0.0, 1e-6);
  EXPECT_NEAR(result.solution.x[1], 1.0, 1e-6);
}

TEST(SolverTest, LargeResidualsNeedTheirOwnCurvature) {
  const auto solve = [](double start, bool residuals) {
    SolverConfig config = presets::InteriorPoint();
    config.curvature = ExactHessian{.residuals = residuals};
    auto solver = Solver::Create(OutOfReach(), config);
    EXPECT_TRUE(solver.ok()) << solver.status();
    return solver->Solve(Vector::Constant(1, start));
  };
  const SolveResult exact = solve(0.5, true), rough = solve(0.5, false);
  EXPECT_EQ(exact.status, SolveStatus::kConverged);
  EXPECT_NEAR(exact.solution.x[0], 0.0, 1e-6);
  EXPECT_LE(exact.stats.iterations, 5);
  EXPECT_GT(rough.stats.iterations, 2 * exact.stats.iterations);

  // Where the exact Hessian is negative, Gauss-Newton replaces it, not a shift.
  const SolveResult far = solve(2.5, true);
  EXPECT_EQ(far.status, SolveStatus::kConverged);
  EXPECT_NEAR(std::cos(far.solution.x[0]), 1.0, 1e-10);
  EXPECT_EQ(far.stats.max_regularization, 0.0);
}

}  // namespace
}  // namespace slop
