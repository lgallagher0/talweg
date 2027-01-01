// Whole solves with SQP and its relatives.

#include "slop/algorithms/sqp/sqp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <numbers>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "slop/core/random_test_util.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/nlp_builder.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/quadratic_test_util.h"
#include "slop/problem/stage_builder.h"
#include "slop/problem/test_problems_test_util.h"
#include "slop/qp/backends.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace slop {
namespace {

using Vector = Eigen::VectorXd;

SolveResult SolveWith(std::unique_ptr<Nlp> problem, const Vector& x,
                      const SolverConfig& config = presets::FilterSqp()) {
  absl::StatusOr<Solver> solver = Solver::Create(std::move(problem), config);
  EXPECT_TRUE(solver.ok()) << solver.status();
  if (!solver.ok()) return {};
  return solver->Solve(x);
}

struct Method {
  std::string name;
  SolverConfig config;
};

std::vector<Method> Methods() {
  SolverConfig line_search = presets::FilterSqp();
  line_search.mechanism = LineSearch{};
  SolverConfig elastic = presets::FilterSqp();
  elastic.relaxation = Elastic{};
  SolverConfig piqp = presets::FilterSqp();
  piqp.subproblem =
      QpSolver{.backend = QpBackendType::kPiqp, .equality_step = true};
  SolverConfig convex_only = presets::FilterSqp();
  convex_only.subproblem = QpSolver{.equality_step = false};
  return {{"FilterSqp", presets::FilterSqp()},
          {"FunnelSqp", presets::FunnelSqp()},
          {"Slqp", presets::Slqp()},
          {"LineSearch", line_search},
          {"Elastic", elastic},
          {"Piqp", piqp},
          {"ConvexOnly", convex_only}};
}

// SLP and SLQP solve linear programs.
bool HasLpSolver(const SolverConfig& config) {
  return !std::holds_alternative<LpSolver>(config.subproblem) ||
         MakeLpBackend().ok();
}

class SqpFamilyTest : public testing::TestWithParam<Method> {
 protected:
  void SetUp() override {
    if (!HasLpSolver(GetParam().config)) GTEST_SKIP() << "built without HiGHS";
  }
};

TEST_P(SqpFamilyTest, SolvesHs071) {
  const SolveResult result =
      SolveWith(std::make_unique<Hs071>(), Eigen::Vector4d(1, 5, 5, 1),
                GetParam().config);
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.objective, 17.0140173, 1e-5);
  EXPECT_LT(result.stats.iterations, 12);
  EXPECT_NEAR(result.solution.z[0], -1.0879, 1e-3);
  EXPECT_NEAR(result.solution.lambda[0], -0.5523, 1e-3);
}

// The minimum of a linear function on a circle: the Hessian is indefinite far
// from the solution.
TEST_P(SqpFamilyTest, FindsTheEdgeOfAnAnnulus) {
  for (const double sign : {-1.0, 1.0}) {
    auto p = std::make_unique<QuadraticNlp>(2);
    p->q << sign, 0.0;
    p->AddRow(Vector::Zero(2), 1.0, 0.5, 2.0);
    const SolveResult result =
        SolveWith(std::move(p), Eigen::Vector2d(0.3, 0.8), GetParam().config);
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_NEAR(result.solution.x[0], -2.0 * sign, 1e-5);
    EXPECT_NEAR(result.solution.lambda[0], 0.5, 1e-5);
  }
}

// x' x / 2 <= 1/2 and x_0 >= 3. Between them, the sum of violations rises by
// x_0 and falls by 1 per unit, so (1, 0) is best.
TEST_P(SqpFamilyTest, ReportsInfeasibleProblems) {
  auto p = std::make_unique<QuadraticNlp>(2);
  p->q << 0.0, 1.0;
  p->AddRow(Vector::Zero(2), 1.0, -kInfinity, 0.5);
  p->AddRow(Vector::Unit(2, 0), 0.0, 3.0, kInfinity);
  const SolveResult result =
      SolveWith(std::move(p), Eigen::Vector2d(0.1, 0.7), GetParam().config);
  EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible);
  EXPECT_NEAR(result.solution.x[0], 1.0, 1e-3);
  EXPECT_NEAR(result.solution.x[1], 0.0, 1e-3);
}

// min (x - 3)^2 / 2 with a soft x <= 1. The violation costs less than keeping
// the row if the weight is below 2.
TEST_P(SqpFamilyTest, SoftL1RowsGiveWayAtTheirWeight) {
  for (const double weight : {0.5, 10.0}) {
    auto p = std::make_unique<QuadraticNlp>(1);
    p->Q(0, 0) = 1.0;
    p->q[0] = -3.0;
    p->AddRow(Vector::Ones(1), 0.0, -kInfinity, 1.0, L1Penalty{weight});
    const SolveResult result =
        SolveWith(std::move(p), Vector::Zero(1), GetParam().config);
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_NEAR(result.solution.x[0], weight < 2.0 ? 3.0 - weight : 1.0, 1e-5);
    EXPECT_NEAR(result.solution.lambda[0], std::min(weight, 2.0), 1e-5);
  }
}

INSTANTIATE_TEST_SUITE_P(All, SqpFamilyTest, testing::ValuesIn(Methods()),
                         [](const auto& info) { return info.param.name; });

TEST(FilterSqpTest, StartsOutsideOfBoundsAndStaysInside) {
  auto p = std::make_unique<QuadraticNlp>(3);
  p->Q.setIdentity();
  p->q << 5.0, -5.0, 0.5;
  p->s.x_lower = Vector::Constant(3, -1.0);
  p->s.x_upper = Vector::Constant(3, 1.0);
  p->s.x_upper[0] = kInfinity;
  p->s.x_lower[1] = -kInfinity;
  const SolveResult result = SolveWith(std::move(p), Eigen::Vector3d(-9, 9, 9));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_EQ(result.solution.x[0], -1.0);
  EXPECT_EQ(result.solution.x[1], 1.0);
  EXPECT_EQ(result.solution.z[0], -4.0);
  EXPECT_EQ(result.solution.z[1], 4.0);
  EXPECT_LE(result.stats.iterations, 2);
}

// The Hessian is indefinite, but positive definite on the null space of the
// constraint, so convergence has to be quadratic.
TEST(FilterSqpTest, KeepsFastConvergenceWithAnIndefiniteHessian) {
  auto p = std::make_unique<QuadraticNlp>(2);
  p->Q.diagonal() << 1.0, -1.0;
  p->AddRow(Eigen::Vector2d(0.1, 1.0), 0.2, 1.0, 1.0);
  const SolveResult result = SolveWith(std::move(p), Eigen::Vector2d(0.5, 1.5));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_LE(result.stats.iterations, 6);
}

// Rows 1 and 2 are the same equation, and x_1 is fixed.
TEST(FilterSqpTest, RedundantRowsAndFixedVariables) {
  auto p = std::make_unique<QuadraticNlp>(3);
  p->Q.setIdentity();
  p->s.x_lower = Eigen::Vector3d(-9.0, 0.7, -9.0);
  p->s.x_upper = Eigen::Vector3d(9.0, 0.7, 9.0);
  p->AddRow(Vector::Ones(3), 0.0, 1.0, 1.0);
  p->AddRow(3.0 * Vector::Ones(3), 0.0, 3.0, 3.0);
  const SolveResult result = SolveWith(std::move(p), Vector::Zero(3));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.x[0], 0.15, 1e-8);
  EXPECT_NEAR(result.solution.x[2], 0.15, 1e-8);
}

TEST(FilterSqpTest, InteriorQpWithoutStages) {
  SolverConfig config = presets::FilterSqp();
  config.subproblem = QpSolver{.backend = QpBackendType::kInterior};
  auto problem = std::make_unique<Hs071>();
  absl::StatusOr<Solver> solver = Solver::Create(std::move(problem), config);
  ASSERT_TRUE(solver.ok()) << solver.status();
  const SolveResult result = solver->Solve(Eigen::Vector4d(1.0, 5.0, 5.0, 1.0));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.objective, 17.0140173, 1e-6);
}

TEST(SlpTest, FindsTheVertexOfANonlinearProblem) {
  if (!HasLpSolver(presets::Slp())) GTEST_SKIP() << "built without HiGHS";
  auto p = std::make_unique<QuadraticNlp>(2);
  p->q << -1.0, -1.0;
  p->AddRow(Eigen::Vector2d(1.0, 0.5), 0.1, -kInfinity, 1.0);
  p->AddRow(Eigen::Vector2d(0.5, 1.0), 0.1, -kInfinity, 1.0);
  const SolveResult result =
      SolveWith(std::move(p), Vector::Zero(2), presets::Slp());
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.x[0], result.solution.x[1], 1e-6);
  EXPECT_LE(result.stats.iterations, 8);
}

// 400 variables, with a sparse layout, in the sparse QP solver: a chain
// x_{i+1} = x_i + 0.1 sin(x_i) + u_i with bounded u, and a nonconvex cost.
class Chain final : public Nlp {
 public:
  static constexpr Index kN = 200;
  NlpStructure s;
  Chain() {
    s.num_variables = 2 * kN;
    s.x_lower = Vector::Constant(2 * kN, -kInfinity);
    s.x_upper = Vector::Constant(2 * kN, kInfinity);
    s.x_lower.tail(kN).setConstant(-0.3);
    s.x_upper.tail(kN).setConstant(0.3);
    s.constraints.push_back({.name = "chain",
                             .lower = Vector::Zero(kN),
                             .upper = Vector::Zero(kN)});
    SparseLayout layout;
    for (Index i = 0; i < kN; ++i) {
      layout.jacobian.nonzeros.emplace_back(i, i);
      if (i > 0) layout.jacobian.nonzeros.emplace_back(i, i - 1);
      layout.jacobian.nonzeros.emplace_back(i, kN + i);
    }
    for (Index i = 0; i < 2 * kN; ++i) {
      layout.hessian.nonzeros.emplace_back(i, i);
    }
    s.layout = layout;
    s.hessian = DerivativeSource::kAnalytic;
  }
  const NlpStructure& structure() const override { return s; }
  double Objective(const ConstVectorRef& x, VectorRef* g) override {
    double sum = 0.0;
    for (Index i = 0; i < kN; ++i) {
      sum += -std::cos(x[i] - 2.0) + 0.5 * x[kN + i] * x[kN + i];
      if (g != nullptr) {
        (*g)[i] = std::sin(x[i] - 2.0);
        (*g)[kN + i] = x[kN + i];
      }
    }
    return sum;
  }
  void Constraints(const ConstVectorRef& x, VectorRef v,
                   MatrixRef* j) override {
    for (Index i = 0; i < kN; ++i) {
      const double before = i > 0 ? x[i - 1] : 0.0;
      v[i] = x[i] - before - 0.1 * std::sin(before) - x[kN + i];
      if (j == nullptr) continue;
      (*j)(i, i) = 1.0;
      if (i > 0) (*j)(i, i - 1) = -1.0 - 0.1 * std::cos(before);
      (*j)(i, kN + i) = -1.0;
    }
  }
  void LagrangianHessian(const ConstVectorRef& x, double w,
                         const ConstVectorRef& y, MatrixRef h) override {
    for (Index i = 0; i < kN; ++i) {
      h(i, i) = w * std::cos(x[i] - 2.0) +
                (i + 1 < kN ? y[i + 1] * 0.1 * std::sin(x[i]) : 0.0);
      h(kN + i, kN + i) = w;
    }
  }
};

TEST(FilterSqpTest, LargeSparseProblem) {
  const SolveResult result =
      SolveWith(std::make_unique<Chain>(), Vector::Zero(2 * Chain::kN));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_LE(result.stats.iterations, 12);
  EXPECT_EQ(result.solution.x[Chain::kN], 0.3);
}

// From an infeasible start, restoration asks whether the Hessian is convex.
TEST(FilterSqpTest, LargeSparseProblemWithoutCurvature) {
  for (const QpBackendType backend :
       {QpBackendType::kPiqp, QpBackendType::kDaqp, QpBackendType::kInterior}) {
    SolverConfig config = presets::FilterSqp();
    config.curvature = ZeroCurvature{};
    config.subproblem = QpSolver{.backend = backend};
    config.max_iterations = 20;
    auto problem = std::make_unique<Chain>();
    problem->s.constraints[0].upper.setConstant(0.5);
    const SolveResult result = SolveWith(
        std::move(problem), Vector::Constant(2 * Chain::kN, 3.0), config);
    EXPECT_LT(result.residuals.primal, 1e-6) << static_cast<int>(backend);
  }
}

// Minimizes |x|^2 / 2 - sum(x) with sum(x) <= 1. Every entry is 1 / n. With
// more than 300 variables, QPs have sparse matrices, but the layout is dense.
TEST(FilterSqpTest, LargeDenseProblem) {
  constexpr Index kSize = 301;
  SolverConfig interior = presets::FilterSqp();
  interior.subproblem = QpSolver{.backend = QpBackendType::kInterior};
  SolverConfig limited = presets::FilterSqp();
  limited.curvature = LBfgs{};
  for (const SolverConfig& config : {interior, limited}) {
    auto p = std::make_unique<QuadraticNlp>(kSize);
    p->Q.setIdentity();
    p->q.setConstant(-1.0);
    p->AddRow(Vector::Ones(kSize), 0.0, -kInfinity, 1.0);
    const SolveResult result =
        SolveWith(std::move(p), Vector::Zero(kSize), config);
    EXPECT_EQ(result.status, SolveStatus::kConverged) << result.message;
    EXPECT_NEAR(result.solution.x[0], 1.0 / kSize, 1e-6);
  }
}

// At the largest weight, the violation of 1e-5 x >= 1 still costs less than
// the objective gains. Restoration gets to x = 1e5.
TEST(FilterSqpTest, ElasticDropsTheObjectiveInTheEnd) {
  auto p = std::make_unique<QuadraticNlp>(2);
  p->Q.setIdentity();
  p->q << -3.0, -1.0;
  p->AddRow(1e-5 * Vector::Unit(2, 0), 0.0, 1.0, kInfinity);
  SolverConfig config = presets::FilterSqp();
  config.relaxation = Elastic{};
  const SolveResult result =
      SolveWith(std::move(p), Eigen::Vector2d(0.1, 0.2), config);
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.x[0], 1e5, 1.0);
}

// Also where the iteration limit ends the search for the least violation.
TEST(FilterSqpTest, ElasticReportsTheViolationWhereItStops) {
  int stopped = 0;
  for (const int seed : {6, 42, 44, 190}) {
    for (int limit = 1; limit < 16; ++limit) {
      std::mt19937 random = SeededRandom(seed);
      auto uniform = UniformReal(-1.0, 1.0);
      const Index n = 2 + seed % 3;
      auto p = std::make_unique<QuadraticNlp>(n);
      p->Q.setIdentity();
      for (double& q : p->q) q = 3.0 * uniform(random);
      for (Index i = 0; i < 2 + seed % 4; ++i) {
        Vector a(n);
        for (double& v : a) v = uniform(random) * (seed % 2 ? 1.0 : 1e-4);
        const double curvature = uniform(random), lower = uniform(random);
        p->AddRow(a, i % 2 ? curvature : 0.0, lower,
                  seed % 5 == 0 ? lower : kInfinity);
      }
      const QuadraticNlp problem = *p;
      SolverConfig config = presets::FilterSqp();
      config.relaxation = Elastic{};
      config.scaling = NoScaling{};
      config.max_iterations = limit;
      const SolveResult result =
          SolveWith(std::move(p), Vector::Ones(n), config);
      stopped += result.status == SolveStatus::kMaxIterations;
      const Vector& x = result.solution.x;
      double violation = 0.0;
      for (Index i = 0; i < problem.A.rows(); ++i) {
        const double c =
            problem.A.row(i).dot(x) + 0.5 * problem.b[i] * x.squaredNorm();
        const auto& row = problem.s.constraints[i];
        violation = std::max({violation, row.lower[0] - c, c - row.upper[0]});
      }
      EXPECT_NEAR(result.residuals.primal, violation, 1e-9)
          << seed << ", " << limit;
    }
  }
  EXPECT_GT(stopped, 0);
}

// x' = x + u from x = 0, in 60 stages.
OcpProblem Integrator(StageBuilder& running, StageBuilder& last) {
  running.SetDynamics(Autodiff(
      1, [](auto&& x, auto&& u, auto&& next) { next[0] = x[0] + u[0]; }));
  OcpProblem problem(Vector::Zero(1));
  problem.AddStages(*running.Build(), 60);
  problem.AddStages(*last.Build(), 1);
  return problem;
}

SolveResult SolveFromRest(OcpProblem problem, const SolverConfig& config) {
  const Trajectory guess = problem.MakeTrajectory();
  absl::StatusOr<Solver> solver = Solver::Create(std::move(problem), config);
  EXPECT_TRUE(solver.ok()) << solver.status();
  return solver->Solve(guess);
}

// Controls of at most 0.1 reach 6, not 10. The limit on x has no lower side,
// and the QP leaves it a multiplier of either sign.
TEST(FilterSqpTest, InactiveRowsDoNotHideInfeasibility) {
  const auto state =
      Autodiff(1, [](auto&& x, auto&&, auto&& out) { out[0] = 1.0 * x[0]; });
  StageBuilder running(Euclidean(1), 1);
  running.AddCost("u", Autodiff(1, [](auto&&, auto&& u, auto&& out) {
                    out[0] = 0.5 * u[0] * u[0];
                  }));
  running.SetControlBounds({.lower = -0.1, .upper = 0.1});
  running.AddConstraint("far", state, {.upper = 100.0});
  StageBuilder last(Euclidean(1), 0);
  last.AddConstraint("goal", state, Equal(10.0));
  const SolveResult result =
      SolveFromRest(Integrator(running, last), presets::FilterSqp());
  EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible);
  EXPECT_LT(result.stats.iterations, 30);
}

// The minimum is 1e4 away, so a radius of 10 has to double 10 times. Without
// the equality step, no step reaches the radius exactly.
TEST(FilterSqpTest, RadiusGrowsWithoutEqualityStep) {
  const auto goal = Autodiff(1, [](auto&& x, auto&&, auto&& out) {
    out[0] = 5e-8 * (x[0] - 1e4) * (x[0] - 1e4);
  });
  StageBuilder running(Euclidean(1), 1);
  running.AddCost("goal", goal);
  running.AddCost("u", Autodiff(1, [](auto&&, auto&& u, auto&& out) {
                    out[0] = 5e-8 * u[0] * u[0];
                  }));
  StageBuilder last(Euclidean(1), 0);
  last.AddCost("goal", goal);
  SolverConfig config = presets::FilterSqp();
  config.subproblem = QpSolver{.equality_step = false};
  const SolveResult result = SolveFromRest(Integrator(running, last), config);
  EXPECT_LT(result.stats.iterations, 40);
  EXPECT_NEAR(result.solution.state(60)[0], 1e4, 1.0);
}

// The same with weaker curvature and a small radius. Interior solutions end
// well short of the radius, and only its multiplier shows that it is active.
TEST(FilterSqpTest, MultipliersOfTheRadiusLetItGrow) {
  const auto goal = Autodiff(1, [](auto&& x, auto&&, auto&& out) {
    out[0] = 5e-6 * (x[0] - 10.0) * (x[0] - 10.0);
  });
  StageBuilder running(Euclidean(1), 1);
  running.AddCost("goal", goal);
  running.AddCost("u", Autodiff(1, [](auto&&, auto&& u, auto&& out) {
                    out[0] = 5e-6 * u[0] * u[0];
                  }));
  StageBuilder last(Euclidean(1), 0);
  last.AddCost("goal", goal);
  SolverConfig config = presets::FilterSqp();
  config.subproblem =
      QpSolver{.backend = QpBackendType::kInterior, .equality_step = false};
  config.tolerances.dual = 1e-9;
  std::get<TrustRegion>(config.mechanism).initial_radius = 0.01;
  const SolveResult result = SolveFromRest(Integrator(running, last), config);
  EXPECT_EQ(result.status, SolveStatus::kConverged) << result.message;
  EXPECT_NEAR(result.solution.state(60)[0], 10.0, 1e-2);
}

// Convexity is assumed here, but the interior method still needs Riccati.
TEST(FilterSqpTest, InteriorQpWithStagesAndNoConvexification) {
  StageBuilder running(Euclidean(1), 1);
  const auto cost = Autodiff(1, [](auto&& x, auto&& u, auto&& out) {
    out[0] = 0.5 * (x[0] - 1.0) * (x[0] - 1.0) + 0.5 * u[0] * u[0];
  });
  running.AddCost("cost", cost);
  StageBuilder last(Euclidean(1), 0);
  SolverConfig config = presets::FilterSqp();
  config.convexification = NoConvexification{};
  config.subproblem =
      QpSolver{.backend = QpBackendType::kInterior, .equality_step = false};
  const SolveResult result = SolveFromRest(Integrator(running, last), config);
  EXPECT_EQ(result.status, SolveStatus::kConverged) << result.message;
}

// A pendulum swung up with weak torque, in 200 steps, as a sparse NLP: angles,
// speeds, torques. It is upright at the end, by its bounds.
class SwingUp final : public Nlp {
 public:
  static constexpr Index kN = 200;
  static constexpr double kStep = 0.02;
  NlpStructure s;
  SwingUp() {
    s.num_variables = 3 * kN;
    s.x_lower = Vector::Constant(3 * kN, -kInfinity);
    s.x_upper = Vector::Constant(3 * kN, kInfinity);
    s.x_lower[kN - 1] = s.x_upper[kN - 1] = std::numbers::pi;
    s.x_lower[2 * kN - 1] = s.x_upper[2 * kN - 1] = 0.0;
    s.x_lower.tail(kN).setConstant(-3.0);
    s.x_upper.tail(kN).setConstant(3.0);
    s.constraints.push_back({.name = "motion",
                             .lower = Vector::Zero(2 * kN),
                             .upper = Vector::Zero(2 * kN)});
    SparseLayout layout;
    for (Index i = 0; i < kN; ++i) {
      auto& jacobian = layout.jacobian.nonzeros;
      jacobian.emplace_back(i, i);
      jacobian.emplace_back(i, kN + i);
      jacobian.emplace_back(kN + i, kN + i);
      jacobian.emplace_back(kN + i, 2 * kN + i);
      if (i > 0) {
        jacobian.emplace_back(i, i - 1);
        jacobian.emplace_back(kN + i, i - 1);
        jacobian.emplace_back(kN + i, kN + i - 1);
      }
      layout.hessian.nonzeros.emplace_back(i, i);
      layout.hessian.nonzeros.emplace_back(2 * kN + i, 2 * kN + i);
    }
    s.layout = layout;
    s.hessian = DerivativeSource::kAnalytic;
  }
  const NlpStructure& structure() const override { return s; }
  double Objective(const ConstVectorRef& x, VectorRef* g) override {
    if (g != nullptr) {
      g->setZero();
      g->tail(kN) = 0.05 * x.tail(kN);
    }
    return 0.025 * x.tail(kN).squaredNorm();
  }
  void Constraints(const ConstVectorRef& x, VectorRef v,
                   MatrixRef* j) override {
    for (Index i = 0; i < kN; ++i) {
      const double angle = i > 0 ? x[i - 1] : 0.0;
      const double speed = i > 0 ? x[kN + i - 1] : 0.0;
      v[i] = x[i] - angle - kStep * x[kN + i];
      v[kN + i] =
          x[kN + i] - speed - kStep * (x[2 * kN + i] - 9.81 * std::sin(angle));
      if (j == nullptr) continue;
      (*j)(i, i) = 1.0;
      (*j)(i, kN + i) = -kStep;
      (*j)(kN + i, kN + i) = 1.0;
      (*j)(kN + i, 2 * kN + i) = -kStep;
      if (i == 0) continue;
      (*j)(i, i - 1) = -1.0;
      (*j)(kN + i, i - 1) = kStep * 9.81 * std::cos(angle);
      (*j)(kN + i, kN + i - 1) = -1.0;
    }
  }
  void LagrangianHessian(const ConstVectorRef& x, double w,
                         const ConstVectorRef& y, MatrixRef h) override {
    for (Index i = 0; i < kN; ++i) {
      h(i, i) =
          i + 1 < kN ? -y[kN + i + 1] * kStep * 9.81 * std::sin(x[i]) : 0.0;
      h(2 * kN + i, 2 * kN + i) = 0.05 * w;
    }
  }
};

// With the second derivatives of the motion, restoration takes more iterations
// than the limit here.
TEST(FilterSqpTest, RestorationTakesLongSteps) {
  const SolveResult result =
      SolveWith(std::make_unique<SwingUp>(), Vector::Zero(3 * SwingUp::kN));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_GT(result.stats.restoration_iterations, 0);
  EXPECT_LT(result.stats.restoration_iterations, 20);
}

// The point of the unit circle that is closest to (2, 1), as the last state of
// two stages. From close to the center, the first step is so long that the
// circle's curvature then outweighs that of the residuals.
TEST(FilterSqpTest, FallsBackToGaussNewton) {
  const auto solve = [](HessianFallback fall_back) {
    StageBuilder first(Euclidean(2), 2);
    first.SetDynamics(Autodiff(2, [](auto&& x, auto&& u, auto&& next) {
      next[0] = x[0] + u[0];
      next[1] = x[1] + u[1];
    }));
    StageBuilder last(Euclidean(2), 0);
    last.AddResidual("distance",
                     Autodiff(2,
                              [](auto&& x, auto&&, auto&& out) {
                                out[0] = x[0] - 2.0;
                                out[1] = x[1] - 1.0;
                              }),
                     LeastSquares{});
    last.AddConstraint(
        "circle",
        Autodiff(1, [](auto&& x, auto&&,
                       auto&& out) { out[0] = x[0] * x[0] + x[1] * x[1]; }),
        Equal(1.0));
    OcpProblem problem(Eigen::Vector2d(0.1, 0.1));
    problem.AddStages(*first.Build(), 1);
    problem.AddStages(*last.Build(), 1);
    SolverConfig config = presets::FilterSqp();
    config.curvature = ExactHessian{.fall_back = fall_back};
    config.subproblem =
        QpSolver{.backend = QpBackendType::kInterior, .equality_step = true};
    const Trajectory guess = problem.MakeTrajectory();
    absl::StatusOr<Solver> solver = Solver::Create(std::move(problem), config);
    EXPECT_TRUE(solver.ok()) << solver.status();
    const SolveResult result = solver->Solve(guess);
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_NEAR(result.solution.state(1)[0], 2.0 / std::sqrt(5.0), 1e-6);
    return result.stats.max_regularization;
  };
  EXPECT_EQ(solve(HessianFallback::kGaussNewton), 0.0);
  EXPECT_GT(solve(HessianFallback::kShift), 0.0);
}

// One iteration can reject many steps. QP solvers give up after the deadline.
TEST(FilterSqpTest, WatchesTheTimeBetweenTrials) {
  int trials = 0;
  NlpBuilder builder(1);
  builder.SetObjective(
      [&trials](const ConstVectorRef& x) {
        if (x[0] == 1.0) return 1.0;
        ++trials;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return std::nan("");
      },
      [](const ConstVectorRef&, VectorRef g) { g[0] = 1.0; });
  SolverConfig config = presets::FilterSqp();
  config.curvature = QuasiNewton{};
  config.max_seconds = 0.02;
  const SolveResult result =
      SolveWith(builder.Build(), Vector::Constant(1, 1.0), config);
  EXPECT_EQ(result.status, SolveStatus::kTimeLimit);
  EXPECT_LE(trials, 1);
}

}  // namespace
}  // namespace slop
