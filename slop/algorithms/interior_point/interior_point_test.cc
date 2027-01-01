// Whole solves with a barrier. Terms are tested against finite differences.

#include "slop/algorithms/interior_point/interior_point.h"

#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "slop/algorithms/interior_point/barrier_handler.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/nlp_builder.h"
#include "slop/problem/quadratic_test_util.h"
#include "slop/problem/stage_builder.h"
#include "slop/problem/test_problems_test_util.h"
#include "slop/solver/config_test_util.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace slop {
namespace {

using Vector = Eigen::VectorXd;
using Quadratic = QuadraticNlp;

SolveResult SolveWith(std::unique_ptr<Nlp> problem, const Vector& x,
                      const SolverConfig& config = presets::InteriorPoint()) {
  absl::StatusOr<Solver> solver = Solver::Create(std::move(problem), config);
  EXPECT_TRUE(solver.ok()) << solver.status();
  if (!solver.ok()) return {};
  return solver->Solve(x);
}

TEST(InteriorPointTest, SolvesHs071) {
  const SolveResult result =
      SolveWith(std::make_unique<Hs071>(), Eigen::Vector4d(1, 5, 5, 1));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.objective, 17.0140173, 1e-5);
  EXPECT_LT(result.stats.iterations, 15);
  EXPECT_NEAR(result.solution.z[0], -1.0879, 1e-3);
  EXPECT_NEAR(result.solution.lambda[0], -0.5523, 1e-3);
}

// Equations alone need no barrier, but restoration does. No point fulfills this
// one, so the filter always gets there.
TEST(InteriorPointTest, RestorationWorksForEquationsAlone) {
  NlpBuilder builder;
  const BlockId x = builder.AddVariables(1);
  builder.AddObjective(
      "f", Autodiff(1, [](auto&& x, auto&& out) { out[0] = x[0]; }), {x});
  builder.AddConstraint(
      "c", Autodiff(1, [](auto&& x, auto&& out) { out[0] = x[0] * x[0]; }),
      Equal(-1.0), {x});
  SolverConfig config = presets::Newton();
  config.acceptance = Filter{};
  config.relaxation = Restoration{};
  const SolveResult result =
      SolveWith(builder.Build(), Vector::Ones(1), config);
  EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible);
}

// Restoration ends at x_0 = 1, where the violation has a minimum, although
// other points are feasible. There the gradient of f does not vanish.
TEST(InteriorPointTest, ResidualsAfterRestorationIncludeTheObjective) {
  NlpBuilder builder;
  const Eigen::Vector2d size(4.0, 2.0);
  const BlockId x = builder.AddVariables(2, {.lower = -size, .upper = size});
  builder.AddObjective(
      "f", Autodiff(1, [](auto&& x, auto&& out) { out[0] = -x[0]; }), {x});
  builder.AddConstraint("c",
                        Autodiff(1,
                                 [](auto&& x, auto&& out) {
                                   out[0] = x[0] * x[0] * x[0] - 3.0 * x[0] +
                                            3.0 + 3.0 * x[1] * x[1];
                                 }),
                        {.upper = 0.0}, {x});
  const SolveResult result = SolveWith(
      builder.Build(), size.cwiseProduct(Eigen::Vector2d(-0.75, 1.0)));
  ASSERT_EQ(result.status, SolveStatus::kNumericalFailure);
  ASSERT_NEAR(result.solution.x[0], 1.0, 1e-3);
  const double slope = 3.0 * std::pow(result.solution.x[0], 2) - 3.0;
  const double dual =
      -1.0 + result.solution.lambda[0] * slope + result.solution.z[0];
  EXPECT_NEAR(result.residuals.dual * result.residuals.scale, std::abs(dual),
              1e-6);
}

TEST(InteriorPointTest, StartsOutsideOfBoundsAndStaysInside) {
  auto p = std::make_unique<Quadratic>(3);
  p->Q.setIdentity();
  p->q << 5.0, -5.0, 0.5;
  p->s.x_lower = Vector::Constant(3, -1.0);
  p->s.x_upper = Vector::Constant(3, 1.0);
  p->s.x_upper[0] = kInfinity;
  p->s.x_lower[1] = -kInfinity;
  const SolveResult result = SolveWith(std::move(p), Eigen::Vector3d(-9, 9, 9));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_GE(result.solution.x[0], -1.0);
  EXPECT_LE(result.solution.x[1], 1.0);
  EXPECT_NEAR((result.solution.x - Eigen::Vector3d(-1, 1, -0.5)).norm(), 0.0,
              1e-5);
  EXPECT_NEAR(result.solution.z[0], -4.0, 1e-4);
  EXPECT_NEAR(result.solution.z[1], 4.0, 1e-4);
}

TEST(InteriorPointTest, HandlesTwoSidedRows) {
  for (const double sign : {-1.0, 1.0}) {
    auto p = std::make_unique<Quadratic>(2);
    p->q << sign, 0.0;
    p->AddRow(Vector::Zero(2), 1.0, 0.5, 2.0);  // An annulus.
    const SolveResult result =
        SolveWith(std::move(p), Eigen::Vector2d(0.3, 0.8));
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_NEAR(result.solution.x[0], -2.0 * sign, 1e-5);
    EXPECT_NEAR(result.solution.lambda[0], 0.5, 1e-5);
  }
}

// min (x - 3)^2 / 2 with a soft x <= 1. The violation costs less than keeping
// the row if the weight is below 2.
TEST(InteriorPointTest, SoftL1RowsGiveWayAtTheirWeight) {
  for (const double weight : {0.5, 10.0}) {
    auto p = std::make_unique<Quadratic>(1);
    p->Q(0, 0) = 1.0;
    p->q[0] = -3.0;
    p->AddRow(Vector::Ones(1), 0.0, -kInfinity, 1.0, L1Penalty{weight});
    const SolveResult result = SolveWith(std::move(p), Vector::Zero(1));
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_NEAR(result.solution.x[0], weight < 2.0 ? 3.0 - weight : 1.0, 1e-5);
    EXPECT_NEAR(result.solution.lambda[0], std::min(weight, 2.0), 1e-5);
  }
}

// min (x - goal)^2 / 2 with a soft x <= 1. Right at the limit the multiplier is
// zero, and next to it almost.
TEST(InteriorPointTest, SoftL2RowsAreExactAtTheirLimit) {
  for (const double weight : {1e-2, 1.0, 1e4, 1e8}) {
    for (const double goal : {0.5, 1.0, 1.0 + 1e-4, 3.0}) {
      SCOPED_TRACE(testing::Message() << weight << " " << goal);
      auto p = std::make_unique<Quadratic>(1);
      p->Q(0, 0) = 1.0;
      p->q[0] = -goal;
      p->AddRow(Vector::Ones(1), 0.0, -kInfinity, 1.0, L2Penalty{weight});
      const SolveResult result = SolveWith(std::move(p), Vector::Zero(1));
      const double v = std::max(0.0, goal - 1.0) / (1.0 + weight);
      EXPECT_EQ(result.status, SolveStatus::kConverged);
      EXPECT_LT(result.stats.iterations, 10);
      EXPECT_NEAR(result.solution.x[0], std::min(goal, 1.0) + v, 1e-6);
      EXPECT_NEAR(result.solution.lambda[0], weight * v, 1e-6);
    }
  }
}

// The pieces of the soft row that a step plans with can go round in circles.
// The solver must not keep an uphill step from there.
TEST(InteriorPointTest, UnfinishedPlansDoNotLeadUphill) {
  auto p = std::make_unique<Quadratic>(2);
  p->Q << -2.0, 2.0, 2.0, -1.0;
  p->q << 3.0, -2.0;
  p->s.x_lower = Vector::Constant(2, -4.0);
  p->s.x_upper = Vector::Constant(2, 4.0);
  p->AddRow(Eigen::Vector2d(-2.0, 2.0), -1.0, -kInfinity, -2.0);
  p->AddRow(Eigen::Vector2d(2.0, 2.0), 1.0, 1.0, kInfinity, L2Penalty{1.0});
  const SolveResult result = SolveWith(std::move(p), Vector::Zero(2));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_LT(result.stats.iterations, 15);
}

// min x^2 / 2 + y^2 / 2 with y = x + u and a soft u >= limit. Without the row,
// u = -x / 2. An inactive row must not change the gain.
TEST(InteriorPointTest, GainsFollowSoftL2Rows) {
  constexpr double kWeight = 2.0;
  for (const double limit : {-2.0, -0.6, -0.4, 1.0}) {
    OcpProblem problem(Vector::Ones(1));
    StageBuilder first(Euclidean(1), 1);
    first.SetDynamics(Autodiff(
        1, [](auto&& x, auto&& u, auto&&, auto&& y) { y[0] = x[0] + u[0]; }));
    first.AddResidual("u", Autodiff(1, [](auto&&, auto&& u, auto&&, auto&& r) {
                        r[0] = u[0];
                      }));
    first.AddConstraint(
        "limit",
        Autodiff(1, [](auto&&, auto&& u, auto&&, auto&& c) { c[0] = u[0]; }),
        {.lower = limit}, L2Penalty{kWeight});
    problem.AddStage(first.Build());
    StageBuilder last(Euclidean(1), 0);
    last.AddResidual("y", Autodiff(1, [](auto&& x, auto&&, auto&&, auto&& r) {
                       r[0] = x[0];
                     }));
    problem.AddStage(last.Build());
    SolverConfig config = presets::InteriorPoint();
    config.feedback_gains = true;
    auto solver = Solver::Create(std::move(problem), config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    const SolveResult result = solver->Solve(solver->MakeTrajectory());
    ASSERT_EQ(result.status, SolveStatus::kConverged);
    ASSERT_FALSE(result.gains.empty());
    EXPECT_NEAR(result.gains[0](0, 0),
                limit < -0.5 ? -0.5 : -1.0 / (2.0 + kWeight), 1e-6);
  }
}

// A circle and a half-space, which some starts only reach by restoration. The
// soft rows are far from fulfilled everywhere.
TEST(InteriorPointTest, RestorationReturnsWithSoftRows) {
  for (const Penalty& soft :
       {Penalty(L1Penalty{100.0}), Penalty(L2Penalty{1e-4})}) {
    for (const double upper : {5.0, kInfinity}) {
      int restorations = 0;
      for (int k = 0; k < 121; ++k) {
        SCOPED_TRACE(k);
        auto p = std::make_unique<Quadratic>(2);
        p->q << 1.0, 0.5;
        p->s.x_lower = Vector::Constant(2, -2.0);
        p->s.x_upper = Vector::Constant(2, 2.0);
        p->AddRow(Vector::Zero(2), 2.0, 1.0, 1.0);
        p->AddRow(Vector::Ones(2), 0.0, 1.0, kInfinity);
        p->AddRow(Vector::Unit(2, 0), 0.0, 5.0, upper, soft);
        const Eigen::Vector2d start(-1.9 + 0.38 * (k / 11),
                                    -1.9 + 0.38 * (k % 11));
        const SolveResult result = SolveWith(std::move(p), start);
        EXPECT_EQ(result.status, SolveStatus::kConverged);
        restorations += result.stats.restoration_iterations > 0;
      }
      EXPECT_GT(restorations, 5);
    }
  }
}

// x^2 <= -1 is violated least at 0. The soft row pulls elsewhere, but
// kLocallyInfeasible is about the violation of hard rows alone.
TEST(InteriorPointTest, InfeasiblePointsIgnoreSoftRows) {
  auto p = std::make_unique<Quadratic>(1);
  p->AddRow(Vector::Zero(1), 2.0, -kInfinity, -1.0);
  p->AddRow(Vector::Ones(1), 0.0, 1.0, kInfinity, L1Penalty{500.0});
  const SolveResult result = SolveWith(std::move(p), Vector::Constant(1, 0.3));
  EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible);
  EXPECT_NEAR(result.solution.x[0], 0.0, 1e-3);
}

// x' x <= 1 and x_0 >= 3. Between them, the sum of violations rises by x_0 and
// falls by 1 per unit, so (1, 0) is best.
TEST(InteriorPointTest, ReportsInfeasibleProblems) {
  auto p = std::make_unique<Quadratic>(2);
  p->q << 0.0, 1.0;
  p->AddRow(Vector::Zero(2), 1.0, -kInfinity, 0.5);
  p->AddRow(Vector::Unit(2, 0), 0.0, 3.0, kInfinity);
  const SolveResult result = SolveWith(std::move(p), Eigen::Vector2d(0.1, 0.7));
  EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible);
  EXPECT_GT(result.stats.restoration_iterations, 0);
  EXPECT_NEAR(result.solution.x[0], 1.0, 1e-4);
  EXPECT_NEAR(result.solution.x[1], 0.0, 1e-4);
}

// The example of Waechter and Biegler (2000) that jams methods which stay
// inside bounds while following linearized constraints:
//   min x0  s.t.  x0^2 - x1 - 1 = 0,  x0 - x2 - 1/2 = 0,  x1, x2 >= 0
// The solution has x0 = 1. The sum of violations also has a minimum at x0 = -1,
// and reporting infeasibility there is correct too. Any other end is a failure.
TEST(InteriorPointTest, DoesNotClaimSuccessAfterAJam) {
  class Jam final : public Nlp {
   public:
    Jam() {
      s.num_variables = 3;
      s.x_lower = Eigen::Vector3d(-kInfinity, 0.0, 0.0);
      s.x_upper = Vector::Constant(3, kInfinity);
      s.constraints.push_back({.name = "c",
                               .lower = Eigen::Vector2d(1.0, 0.5),
                               .upper = Eigen::Vector2d(1.0, 0.5),
                               .soft = {}});
      s.hessian = DerivativeSource::kAnalytic;
    }
    const NlpStructure& structure() const override { return s; }
    double Objective(const ConstVectorRef& x, VectorRef* g) override {
      if (g != nullptr) *g = Vector::Unit(3, 0);
      return x[0];
    }
    void Constraints(const ConstVectorRef& x, VectorRef v,
                     MatrixRef* j) override {
      v << x[0] * x[0] - x[1], x[0] - x[2];
      if (j != nullptr) j->dense() << 2.0 * x[0], -1.0, 0.0, 1.0, 0.0, -1.0;
    }
    void LagrangianHessian(const ConstVectorRef&, double,
                           const ConstVectorRef& y, MatrixRef h) override {
      h(0, 0) = 2.0 * y[0];
      h(1, 0) = h(2, 0) = h(1, 1) = h(2, 1) = h(2, 2) = 0.0;
    }
    NlpStructure s;
  };
  for (const Eigen::Vector3d& start :
       {Eigen::Vector3d(-2, 3, 1), Eigen::Vector3d(-2, 1, 1),
        Eigen::Vector3d(-0.4, 1, 1), Eigen::Vector3d(0.1, 5, 1),
        Eigen::Vector3d(3, 1, 1)}) {
    const SolveResult result = SolveWith(std::make_unique<Jam>(), start);
    if (start[0] < 0.0 && result.status == SolveStatus::kLocallyInfeasible) {
      EXPECT_NEAR(result.solution.x[0], -1.0, 1e-3);
      continue;
    }
    EXPECT_EQ(result.status, SolveStatus::kConverged) << start.transpose();
    EXPECT_NEAR(result.solution.x[0], 1.0, 1e-5);
  }
}

// The first two x are held at their bounds by the row, so nothing lies
// strictly inside, and multipliers are not unique.
TEST(InteriorPointTest, SolvesProblemsWithoutAnInterior) {
  for (const double size : {0.0, 1000.0}) {
    auto p = std::make_unique<Quadratic>(3);
    p->Q.setIdentity();
    p->q << -1.0, 2.0, -1.0;
    p->s.x_lower = Vector::Constant(3, size);
    p->s.x_upper = Vector::Constant(3, kInfinity);
    p->AddRow(Eigen::Vector3d(1, 1, 0), 0.0, 2.0 * size, 2.0 * size);
    const SolveResult result =
        SolveWith(std::move(p), Vector::Constant(3, size + 1.0));
    EXPECT_EQ(result.status, SolveStatus::kConverged) << size;
    EXPECT_NEAR(result.solution.x[0], size, 1e-6);
    EXPECT_NEAR(result.solution.x[2], std::max(1.0, size), 1e-5);
  }
}

// The jam above, next to two variables that a row holds at their bounds, so
// that nothing lies strictly inside. They have nothing to do with the rest, and
// may not keep restoration from returning.
TEST(InteriorPointTest, RestorationWorksWithoutAnInterior) {
  class Jam final : public Nlp {
   public:
    explicit Jam(double size) {
      s.num_variables = 5;
      s.x_lower = Vector::Constant(5, size);
      s.x_lower.head(3) << -kInfinity, 0.0, 0.0;
      s.x_upper = Vector::Constant(5, kInfinity);
      const Eigen::Vector3d sides(1.0, 0.5, 2.0 * size);
      s.constraints.push_back(
          {.name = "c", .lower = sides, .upper = sides, .soft = {}});
      s.hessian = DerivativeSource::kAnalytic;
    }
    const NlpStructure& structure() const override { return s; }
    double Objective(const ConstVectorRef& x, VectorRef* g) override {
      if (g != nullptr) *g = Vector::Unit(5, 0);
      return x[0];
    }
    void Constraints(const ConstVectorRef& x, VectorRef v,
                     MatrixRef* j) override {
      v << x[0] * x[0] - x[1], x[0] - x[2], x[3] + x[4];
      if (j == nullptr) return;
      j->dense() << 2.0 * x[0], -1.0, 0.0, 0.0, 0.0,  //
          1.0, 0.0, -1.0, 0.0, 0.0,                   //
          0.0, 0.0, 0.0, 1.0, 1.0;
    }
    void LagrangianHessian(const ConstVectorRef&, double,
                           const ConstVectorRef& y, MatrixRef h) override {
      for (Index c = 0; c < 5; ++c) {
        for (Index r = c; r < 5; ++r) h(r, c) = 0.0;
      }
      h(0, 0) = 2.0 * y[0];
    }
    NlpStructure s;
  };
  int restorations = 0;
  for (const double size : {0.0, 1000.0}) {
    for (int k = 0; k < 40; ++k) {
      SCOPED_TRACE(testing::Message() << "size " << size << " start " << k);
      Vector start = Vector::Constant(5, size + (k % 3 == 0 ? 1e-9 : 1.0));
      start.head(3) << -3.0 + 0.15 * k, 0.5 + 0.1 * (k % 7), 1.0;
      const SolveResult result = SolveWith(std::make_unique<Jam>(size), start);
      restorations += result.stats.restoration_iterations > 0;
      EXPECT_LT(result.stats.iterations, 300);
      if (result.status == SolveStatus::kLocallyInfeasible) {
        EXPECT_NEAR(result.solution.x[0], -1.0, 1e-3);
      } else {
        EXPECT_EQ(result.status, SolveStatus::kConverged);
        // Multipliers of the row without an interior reach 1e6. The error is
        // measured relative to them, so mu may stay at up to 1e-4.
        EXPECT_NEAR(result.solution.x[0], 1.0, 1e-4);
      }
    }
  }
  EXPECT_GT(restorations, 10);
}

// Such as the answer of a method without a barrier.
TEST(InteriorPointTest, WarmStartsFindTheirOwnMu) {
  absl::StatusOr<Solver> solver =
      Solver::Create(std::make_unique<Hs071>(), presets::InteriorPoint());
  ASSERT_TRUE(solver.ok());
  const SolveResult cold = solver->Solve(Eigen::Vector4d(1, 5, 5, 1));
  Trajectory guess = cold.solution;
  guess.barrier = 0.0;
  const SolveResult warm = solver->Solve(guess);
  EXPECT_EQ(warm.status, SolveStatus::kConverged);
  EXPECT_LE(warm.stats.iterations, 3);
}

TEST(InteriorPointTest, WarmStartsTakeFewIterations) {
  absl::StatusOr<Solver> solver =
      Solver::Create(std::make_unique<Hs071>(), presets::InteriorPoint());
  ASSERT_TRUE(solver.ok());
  const SolveResult cold = solver->Solve(Eigen::Vector4d(1, 5, 5, 1));
  const SolveResult warm = solver->Solve(cold.solution);
  EXPECT_EQ(warm.status, SolveStatus::kConverged);
  EXPECT_LE(warm.stats.iterations, 3);
  Trajectory moved = cold.solution;
  moved.x.array() += 1e-3;
  const SolveResult near = solver->Solve(moved);
  EXPECT_EQ(near.status, SolveStatus::kConverged);
  EXPECT_LT(near.stats.iterations, cold.stats.iterations);
  EXPECT_NEAR(near.objective, 17.0140173, 1e-5);
}

TEST(PenalizedInteriorPointTest, SolvesHs071) {
  const SolveResult result =
      SolveWith(std::make_unique<Hs071>(), Eigen::Vector4d(1, 5, 5, 1),
                PenalizedInteriorPoint());
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.objective, 17.0140173, 1e-5);
}

// Two equalities that contradict each other.
TEST(PenalizedInteriorPointTest, ReportsInfeasibleProblems) {
  auto p = std::make_unique<Quadratic>(2);
  p->Q.setIdentity();
  p->s.x_lower = Vector::Zero(2);
  p->AddRow(Vector::Ones(2), 0.0, 1.0, 1.0);
  p->AddRow(Vector::Ones(2), 0.0, 3.0, 3.0);
  const SolveResult result = SolveWith(std::move(p), Eigen::Vector2d(0.1, 0.7),
                                       PenalizedInteriorPoint());
  EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible);
  EXPECT_NEAR(result.solution.x.sum(), 2.0, 1e-3);
}

// The step model has to be the derivative of phi, for every kind of variable.
TEST(BarrierHandlerTest, ModelIsTheDerivativeOfPhi) {
  auto problem = std::make_unique<Quadratic>(3);
  problem->s.x_lower = Eigen::Vector3d(0.0, -kInfinity, -1.0);
  problem->s.x_upper = Eigen::Vector3d(kInfinity, 2.0, 1.0);
  problem->AddRow(Eigen::Vector3d(1, 2, 3), 0.0, -1.0, 5.0);
  problem->AddRow(Eigen::Vector3d(1, -2, 0), 1.0, -4.0, kInfinity,
                  L1Penalty{3.0});
  problem->AddRow(Eigen::Vector3d(0, 1, 1), 0.0, 1.0, 1.0, L1Penalty{2.0});
  const auto evaluator = *MakeEvaluator(std::move(problem), {});
  evaluator->StartSolve();
  const ProblemInfo& info = evaluator->info();
  const std::vector<RowTreatment> rows =
      AssignTreatments(info, presets::InteriorPoint());
  BarrierHandler handler({}, {}, info, rows);

  Iterate it;
  it.Resize(info);
  it.x << 0.5, 0.3, 0.2;
  Values values;
  values.rows.setZero(3);
  ASSERT_TRUE(evaluator->EvaluateValues(it.x, &values));
  handler.PreparePoint(nullptr, &it);
  handler.Initialize(nullptr, values, &it);
  it.slack[2] = 1.0;

  Step step;
  step.Resize(info);
  step.dx << 0.3, -0.7, 0.4;
  step.lambda << 0.2, -0.1, 0.4;
  step.jacobian_dx << 0.1, 0.5, -0.3;
  handler.CompleteStep(it, values, &step);
  const auto phi = [&](double t) {
    Iterate moved = it;
    moved.x += t * step.dx;
    moved.slack += t * step.slack;
    moved.above += t * step.above;
    moved.below += t * step.below;
    Measures m;
    handler.AddMeasures(moved, values, &m);
    return m.objective;
  };
  const double h = 1e-6;
  EXPECT_NEAR(step.model.linear, (phi(h) - phi(-h)) / (2.0 * h),
              1e-6 * std::abs(step.model.linear));
  EXPECT_GT(step.max_primal, 0.0);
  EXPECT_LE(step.max_primal, 1.0);
}

// Huge multipliers mean that nothing lies strictly inside. The bound then gives
// way, but never by more than 1% of the tolerance in all.
TEST(BarrierHandlerTest, MakesRoomWhereMultipliersExplode) {
  auto problem = std::make_unique<Quadratic>(2);
  problem->s.x_lower = Vector::Zero(2);
  problem->s.x_upper = Vector::Constant(2, kInfinity);
  const auto evaluator = *MakeEvaluator(std::move(problem), {});
  evaluator->StartSolve();
  const ProblemInfo& info = evaluator->info();
  BarrierHandler handler({}, {}, info,
                         AssignTreatments(info, presets::InteriorPoint()));
  Iterate it;
  it.Resize(info);
  it.x.setConstant(1e-13);
  Values values;
  ASSERT_TRUE(evaluator->EvaluateValues(it.x, &values));
  handler.PreparePoint(nullptr, &it);
  handler.Initialize(nullptr, values, &it);

  // Which bounds are in force shows in sigma = z / gap.
  const auto gaps = [&](const Eigen::Vector2d& z) -> Eigen::Vector2d {
    it.x.setConstant(1e-13);
    it.z_lower = z;
    handler.StepAccepted(values, &it);
    KktSystem system;
    system.jacobian = &evaluator->derivatives().jacobian;
    system.Reset();
    Vector rhs = Vector::Zero(2);
    handler.AddKkt(it, values, &system, rhs);
    return it.z_lower.cwiseQuotient(system.diagonal);
  };
  const Eigen::Vector2d first = gaps({1e9, 1e12});
  EXPECT_NEAR(first[0], 1e-13, 1e-16);
  EXPECT_NEAR(first[1], 0.1 / 1e10, 1e-13);
  handler.set_mu(1e4);  // Now it would like to move by 1e-6.
  EXPECT_NEAR(gaps({1e9, 1e12})[1], 1e-8, 1e-12);
}

// Restoration starts where another handler stands, which may have moved its
// bounds by more than this one would on its own.
TEST(BarrierHandlerTest, MovesBoundsToContainAPoint) {
  auto problem = std::make_unique<Quadratic>(1);
  problem->s.x_lower = Vector::Zero(1);
  problem->s.x_upper = Vector::Constant(1, kInfinity);
  const auto evaluator = *MakeEvaluator(std::move(problem), {});
  evaluator->StartSolve();
  const ProblemInfo& info = evaluator->info();
  BarrierHandler handler({}, {}, info,
                         AssignTreatments(info, presets::InteriorPoint()));
  Iterate it;
  it.Resize(info);
  it.x[0] = -1e-9;
  it.z_lower[0] = 1.0;
  Values values;
  handler.StepAccepted(values, &it);
  Measures measures;
  handler.AddMeasures(it, values, &measures);
  EXPECT_TRUE(std::isfinite(measures.objective));
  EXPECT_GT(it.z_lower[0], 0.0);
}

// What it may move by there can be less than an ulp of the bound. The gap would
// stay zero, and the multiplier would become infinite.
TEST(BarrierHandlerTest, MakesRoomThatSurvivesRounding) {
  auto problem = std::make_unique<Quadratic>(1);
  problem->s.x_lower = Vector::Constant(1, -1.9565165180377155);
  problem->s.x_upper = Vector::Constant(1, kInfinity);
  const double bound = problem->s.x_lower[0];
  const auto evaluator = *MakeEvaluator(std::move(problem), {});
  evaluator->StartSolve();
  const ProblemInfo& info = evaluator->info();
  BarrierHandler handler({}, {}, info,
                         AssignTreatments(info, presets::InteriorPoint()));
  Iterate it;
  it.Resize(info);
  it.x.setConstant(bound + 1.0);
  Values values;
  ASSERT_TRUE(evaluator->EvaluateValues(it.x, &values));
  handler.PreparePoint(nullptr, &it);
  handler.Initialize(nullptr, values, &it);
  handler.set_mu(9e-8);
  it.x.setConstant(bound);
  it.z_lower.setConstant(3e10);
  handler.StepAccepted(values, &it);
  EXPECT_TRUE(it.z_lower.allFinite());
  EXPECT_GT(it.z_lower[0], 0.0);
}

}  // namespace
}  // namespace slop
