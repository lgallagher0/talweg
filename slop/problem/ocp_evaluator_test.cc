#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/evaluator.h"
#include "slop/problem/loss.h"
#include "slop/problem/ocp_test_problems_test_util.h"
#include "slop/problem/stage_builder.h"

namespace slop {
namespace {

using ::testing::HasSubstr;

template <typename Problem>
std::unique_ptr<Evaluator> Make(Problem problem,
                                const EvaluatorOptions& options = {}) {
  auto evaluator = MakeEvaluator(std::move(problem), options);
  EXPECT_TRUE(evaluator.ok()) << evaluator.status();
  (*evaluator)->StartSolve();
  return *std::move(evaluator);
}

Eigen::VectorXd Weights(Index n) {
  return Eigen::VectorXd::LinSpaced(n, -1.0, 2.0).array().sin();
}

void ExpectNear(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b,
                double tolerance, const std::string& what) {
  ASSERT_EQ(a.rows(), b.rows()) << what;
  ASSERT_EQ(a.cols(), b.cols()) << what;
  for (Index j = 0; j < a.cols(); ++j) {
    for (Index i = 0; i < a.rows(); ++i) {
      ASSERT_NEAR(a(i, j), b(i, j), tolerance)
          << what << " at (" << i << ", " << j << ")";
    }
  }
}

void ExpectFirstDerivativesMatch(Evaluator& evaluator,
                                 const Eigen::VectorXd& x) {
  ASSERT_TRUE(evaluator.EvaluateDerivatives(x));
  const Index n = evaluator.info().num_steps;
  const Eigen::VectorXd gradient = evaluator.derivatives().gradient;
  const Eigen::MatrixXd jacobian = evaluator.derivatives().jacobian.ToDense();
  Eigen::VectorXd expected_gradient(n);
  Eigen::MatrixXd expected_jacobian(jacobian.rows(), n);
  const double h = 1e-6;
  Values plus, minus;
  Eigen::VectorXd point = x;
  for (Index j = 0; j < n; ++j) {
    const Eigen::VectorXd dx = h * Eigen::VectorXd::Unit(n, j);
    evaluator.Integrate(x, dx, point);
    ASSERT_TRUE(evaluator.EvaluateValues(point, &plus));
    evaluator.Integrate(x, -dx, point);
    ASSERT_TRUE(evaluator.EvaluateValues(point, &minus));
    expected_gradient[j] = (plus.objective - minus.objective) / (2 * h);
    expected_jacobian.col(j) = (plus.rows - minus.rows) / (2 * h);
  }
  ExpectNear(gradient, expected_gradient, 1e-7, "gradient");
  ExpectNear(jacobian, expected_jacobian, 1e-7, "Jacobian");
}

// Clears every source of derivatives, or only some of them.
OcpProblem WithDifferences(OcpProblem problem, bool first, bool second) {
  for (Index k = 0; k < problem.num_stages(); ++k) {
    StageStructure& s =
        static_cast<RandomStage&>(problem.stage(k)).mutable_structure();
    constexpr auto kDifference = DerivativeSource::kFiniteDifference;
    if (first) {
      s.cost_gradient = s.residual_jacobian = kDifference;
      s.dynamics_jacobian = s.constraint_jacobian = kDifference;
    }
    if (second) {
      s.cost_hessian = s.dynamics_hessian = s.constraint_hessian = kDifference;
      s.residual_hessian = kDifference;
    }
  }
  return problem;
}

class OcpEvaluatorTest : public ::testing::TestWithParam<bool> {
 protected:
  OcpProblem Problem() const {
    return MakeIrregularProblem({.rotations = GetParam()});
  }
};

INSTANTIATE_TEST_SUITE_P(, OcpEvaluatorTest, ::testing::Bool(),
                         [](const auto& info) {
                           return info.param ? "Rotations" : "Euclidean";
                         });

TEST_P(OcpEvaluatorTest, FirstDerivatives) {
  for (bool differences : {false, true}) {
    auto evaluator = Make(WithDifferences(Problem(), differences, false));
    const Eigen::VectorXd x = RandomPoint(Problem(), 7);
    ExpectFirstDerivativesMatch(*evaluator, x);
    evaluator->SetScaling(0.5, Eigen::VectorXd::LinSpaced(
                                   evaluator->info().groups.size(), 0.5, 3.0));
    ExpectFirstDerivativesMatch(*evaluator, x);
  }
}

// Both must agree entry by entry, whatever the source of the derivatives.
TEST_P(OcpEvaluatorTest, MatchesAsNlp) {
  for (bool differences : {false, true}) {
    auto native = Make(WithDifferences(Problem(), differences, differences));
    auto flat =
        Make(AsNlp(WithDifferences(Problem(), differences, differences)));
    const ProblemInfo& a = native->info();
    const ProblemInfo& b = flat->info();
    EXPECT_EQ(a.lower, b.lower);
    EXPECT_EQ(a.upper, b.upper);
    EXPECT_EQ(a.point_of_step, b.point_of_step);
    EXPECT_EQ(a.row_lower, b.row_lower);
    EXPECT_EQ(a.row_upper, b.row_upper);
    EXPECT_EQ(a.row_type, b.row_type);
    EXPECT_EQ(a.row_group, b.row_group);
    const Eigen::VectorXd scale =
        Eigen::VectorXd::LinSpaced(a.groups.size(), 0.5, 3.0);
    native->SetScaling(0.7, scale);
    flat->SetScaling(0.7, scale);
    for (int seed : {1, 2}) {
      const Eigen::VectorXd x = RandomPoint(Problem(), seed);
      Values u, v;
      ASSERT_TRUE(native->EvaluateValues(x, &u));
      ASSERT_TRUE(flat->EvaluateValues(x, &v));
      EXPECT_NEAR(u.objective, v.objective, 1e-13);
      ExpectNear(u.rows, v.rows, 1e-13, "rows");
      ASSERT_TRUE(native->EvaluateDerivatives(x));
      ASSERT_TRUE(flat->EvaluateDerivatives(x));
      ExpectNear(native->derivatives().gradient, flat->derivatives().gradient,
                 1e-13, "gradient");
      ExpectNear(native->derivatives().gauss_newton_diagonal,
                 flat->derivatives().gauss_newton_diagonal, 1e-12, "diagonal");
      ExpectNear(native->derivatives().jacobian.ToDense(),
                 flat->derivatives().jacobian.ToDense(), 1e-13, "Jacobian");
      const Eigen::VectorXd w = Weights(a.num_rows);
      for (const HessianParts parts :
           {HessianParts{}, HessianParts{.dynamics = false},
            HessianParts{.objective = 0.0},
            HessianParts{.objective = 2.0, .constraints = false},
            HessianParts{.residuals = false}}) {
        ASSERT_TRUE(native->EvaluateHessian(parts, w));
        ASSERT_TRUE(flat->EvaluateHessian(parts, w));
        ExpectNear(native->hessian().ToDense(), flat->hessian().ToDense(),
                   1e-12, "Hessian");
      }
    }
  }
}

TEST_P(OcpEvaluatorTest, SecondDerivatives) {
  // The stages' own dynamics Hessian is only right without rotations.
  OcpProblem problem = Problem();
  for (Index k = 0; k < problem.num_stages() && GetParam(); ++k) {
    static_cast<RandomStage&>(problem.stage(k))
        .mutable_structure()
        .dynamics_hessian = DerivativeSource::kFiniteDifference;
  }
  const Eigen::VectorXd x = RandomPoint(problem, 3);
  auto exact = Make(problem.Clone());
  auto mixed = Make(WithDifferences(problem.Clone(), false, true));
  auto rough = Make(WithDifferences(problem.Clone(), true, true));
  for (Evaluator* evaluator : {exact.get(), mixed.get(), rough.get()}) {
    ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
  }
  const Eigen::VectorXd w = Weights(exact->info().num_rows);
  for (const HessianParts parts :
       {HessianParts{}, HessianParts{.objective = 0.0, .constraints = false},
        HessianParts{.dynamics = false, .constraints = false},
        HessianParts{.objective = 0.0, .dynamics = false}}) {
    for (Evaluator* evaluator : {exact.get(), mixed.get(), rough.get()}) {
      ASSERT_TRUE(evaluator->EvaluateHessian(parts, w));
    }
    EXPECT_GT(exact->hessian().ToDense().norm(), 0.1);
    ExpectNear(mixed->hessian().ToDense(), exact->hessian().ToDense(), 3e-6,
               "Hessian from Jacobians");
    ExpectNear(rough->hessian().ToDense(), exact->hessian().ToDense(), 1e-4,
               "Hessian from values");
  }

  // Independent of any code above: second differences of f + w' c. With
  // rotations, the dynamics are left out, since the second derivatives of
  // Difference are left out on purpose.
  const HessianParts parts = {.dynamics = !GetParam()};
  Eigen::VectorXd used = w;
  for (Index i = 0; i < w.size(); ++i) {
    if (exact->info().role(i) != RowRole::kConstraint && GetParam())
      used[i] = 0;
  }
  auto evaluator = Make(problem.Clone());
  ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
  ASSERT_TRUE(evaluator->EvaluateHessian(parts, w));
  const Eigen::MatrixXd hessian = evaluator->hessian().ToDense();
  const Index n = evaluator->info().num_steps;
  // Truncation costs h^2 times fourth derivatives of up to several hundred, and
  // roundoff 1e-16 / h^2 times the value.
  const double h = 1e-4;
  Values values;
  Eigen::VectorXd point = x;
  const auto value = [&](Index i, double a, Index j, double b) {
    Eigen::VectorXd dx = Eigen::VectorXd::Zero(n);
    dx[i] += a * h;
    dx[j] += b * h;
    evaluator->Integrate(x, dx, point);
    EXPECT_TRUE(evaluator->EvaluateValues(point, &values));
    return values.objective + used.dot(values.rows);
  };
  Eigen::MatrixXd expected(n, n);
  for (Index j = 0; j < n; ++j) {
    for (Index i = 0; i < n; ++i) {
      expected(i, j) = (value(i, 1, j, 1) - value(i, 1, j, -1) -
                        value(i, -1, j, 1) + value(i, -1, j, -1)) /
                       (4 * h * h);
    }
  }
  ExpectNear(hessian, expected, 1e-5, "Hessian");
}

// Hessians leave out how Difference curves with both of its points, which
// couples a stage to the next state. That changes nothing for steps that keep
// every gap constant to first order, even where the gaps are not zero: moving
// the next state R by R * exp(w) and the prediction P along, by
// exp(w') = (inv(R) P)' exp(w) (inv(R) P), leaves inv(R) P as it is.
TEST_P(OcpEvaluatorTest, HessianIsExactAlongLinearizedDynamics) {
  OcpProblem problem = Problem();
  for (Index k = 0; k < problem.num_stages(); ++k) {
    // The stages' own dynamics Hessian is only right without rotations.
    static_cast<RandomStage&>(problem.stage(k))
        .mutable_structure()
        .dynamics_hessian = DerivativeSource::kFiniteDifference;
  }
  const Eigen::VectorXd x = RandomPoint(problem, 3);
  auto evaluator = Make(problem.Clone());
  ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
  Eigen::VectorXd w = Weights(evaluator->info().num_rows);
  // Rows of the initial state are not gaps between stages.
  w.head(evaluator->info().ocp->num_initial_rows).setZero();
  ASSERT_TRUE(evaluator->EvaluateHessian({.objective = 0.0}, w));
  const Eigen::MatrixXd hessian = evaluator->hessian().ToDense();
  const Eigen::MatrixXd jacobian = evaluator->derivatives().jacobian.ToDense();
  const OcpOffsets& layout = *evaluator->info().ocp;
  Eigen::MatrixXd gaps(0, jacobian.cols());
  for (const StageOffsets& s : layout.stages) {
    const Index rows = gaps.rows();
    gaps.conservativeResize(rows + s.num_dynamics, Eigen::NoChange);
    gaps.bottomRows(s.num_dynamics) =
        jacobian.middleRows(s.dynamics, s.num_dynamics);
  }
  Values values;
  ASSERT_TRUE(evaluator->EvaluateValues(x, &values));
  double largest_gap = 0.0;
  for (const StageOffsets& s : layout.stages) {
    if (s.num_dynamics == 0) continue;
    largest_gap = std::max(
        largest_gap,
        values.rows.segment(s.dynamics, s.num_dynamics).cwiseAbs().maxCoeff());
  }
  ASSERT_GT(largest_gap, 0.1);

  const Eigen::MatrixXd free = gaps.fullPivLu().kernel();
  Eigen::VectorXd point = x;
  const auto lagrangian = [&](const Eigen::VectorXd& step) {
    evaluator->Integrate(x, step, point);
    EXPECT_TRUE(evaluator->EvaluateValues(point, &values));
    return w.dot(values.rows);
  };
  const double h = 1e-3,
               middle = lagrangian(Eigen::VectorXd::Zero(free.rows()));
  for (Index i = 0; i < free.cols(); ++i) {
    for (Index j = 0; j <= i; ++j) {
      // Sums of two directions give the mixed second derivatives too.
      const Eigen::VectorXd d = (free.col(i) + free.col(j)).normalized();
      const auto second = [&](double t) {
        return (lagrangian(t * d) - 2 * middle + lagrangian(-t * d)) / (t * t);
      };
      const double expected = (4 * second(h) - second(2 * h)) / 3;
      EXPECT_NEAR(d.dot(hessian.selfadjointView<Eigen::Lower>() * d), expected,
                  1e-6)
          << i << ", " << j;
    }
  }
}

TEST_P(OcpEvaluatorTest, SourcesCanBeMixedByGroup) {
  OcpProblem problem = Problem();
  for (Index k = 0; k < problem.num_stages(); ++k) {
    StageStructure& s =
        static_cast<RandomStage&>(problem.stage(k)).mutable_structure();
    if (!s.constraints.empty()) {
      s.constraints.back().jacobian = DerivativeSource::kFiniteDifference;
      s.constraints.back().hessian = DerivativeSource::kFiniteDifference;
    }
    if (!s.residuals.empty()) {
      s.residuals.back().jacobian = DerivativeSource::kFiniteDifference;
    }
  }
  auto exact = Make(Problem());
  auto mixed = Make(std::move(problem));
  const Eigen::VectorXd x = RandomPoint(Problem(), 5);
  ASSERT_TRUE(exact->EvaluateDerivatives(x));
  ASSERT_TRUE(mixed->EvaluateDerivatives(x));
  const Eigen::MatrixXd a = exact->derivatives().jacobian.ToDense();
  const Eigen::MatrixXd b = mixed->derivatives().jacobian.ToDense();
  ExpectNear(a, b, 1e-9, "Jacobian");
  const StageOffsets& s = exact->info().ocp->stages[0];
  EXPECT_EQ(a.row(s.constraints), b.row(s.constraints));
  EXPECT_NE(a.row(s.constraints + 1), b.row(s.constraints + 1));
  ExpectNear(exact->derivatives().gradient, mixed->derivatives().gradient, 1e-9,
             "gradient");
  const HessianParts parts = {.dynamics = false};
  const Eigen::VectorXd w = Weights(a.rows());
  ASSERT_TRUE(exact->EvaluateHessian(parts, w));
  ASSERT_TRUE(mixed->EvaluateHessian(parts, w));
  ExpectNear(exact->hessian().ToDense(), mixed->hessian().ToDense(), 1e-4,
             "Hessian");
}

TEST_P(OcpEvaluatorTest, CallsNewPointOnlyForStagesThatMoved) {
  auto evaluator = Make(Problem());
  OcpProblem& problem = *evaluator->ocp_problem();
  const auto new_points = [&](Index k) {
    return std::exchange(static_cast<RandomStage&>(problem.stage(k)).new_points,
                         0);
  };
  Eigen::VectorXd x = RandomPoint(problem, 1);
  Values values;
  ASSERT_TRUE(evaluator->EvaluateValues(x, &values));
  ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
  for (Index k = 0; k < 4; ++k) EXPECT_EQ(new_points(k), 1);
  // A control of stage 2.
  const Eigen::VectorXd before = x;
  x[evaluator->info().stage_points[2].u] += 0.1;
  ASSERT_TRUE(evaluator->EvaluateValues(x, &values));
  for (Index k = 0; k < 4; ++k) EXPECT_EQ(new_points(k), k == 2);
  // The Hessian belongs to the point before.
  ASSERT_TRUE(evaluator->EvaluateHessian({}, Weights(values.rows.size())));
  for (Index k = 0; k < 4; ++k) EXPECT_EQ(new_points(k), k == 2);
  // Parameters reach every stage.
  x = before;
  x[x.size() - 1] += 0.1;
  ASSERT_TRUE(evaluator->EvaluateValues(x, &values));
  for (Index k = 0; k < 4; ++k) EXPECT_EQ(new_points(k), 1);
  evaluator->StartSolve();
  ASSERT_TRUE(evaluator->EvaluateValues(x, &values));
  for (Index k = 0; k < 4; ++k) EXPECT_EQ(new_points(k), 1);
}

TEST_P(OcpEvaluatorTest, RolloutsCostOneEvaluation) {
  auto evaluator = Make(Problem());
  OcpProblem& problem = *evaluator->ocp_problem();
  Eigen::VectorXd x = RandomPoint(problem, 1);
  // Later states are not there yet.
  const ProblemInfo& info = evaluator->info();
  for (Index k = 1; k < 4; ++k) {
    x.segment(info.stage_points[k].x, info.stage_points[k].nx)
        .setConstant(kInfinity);
  }
  for (Index k = 0; k < 3; ++k) {
    const StagePoints& next = info.stage_points[k + 1];
    Eigen::VectorXd predicted(next.nx);
    ASSERT_TRUE(evaluator->PredictNextState(k, x, predicted));
    x.segment(next.x, next.nx) = predicted;
  }
  Values values;
  ASSERT_TRUE(evaluator->EvaluateValues(x, &values));
  EXPECT_EQ(evaluator->counts().constraints, 1);
  for (Index k = 0; k < 3; ++k) {
    EXPECT_EQ(static_cast<RandomStage&>(problem.stage(k)).dynamics_calls, 1);
    const StageOffsets& s = info.ocp->stages[k];
    EXPECT_LT(values.rows.segment(s.dynamics, s.num_dynamics).norm(), 1e-14);
  }
  // The next one is not free.
  x[0] += 0.1;
  ASSERT_TRUE(evaluator->EvaluateValues(x, &values));
  EXPECT_EQ(evaluator->counts().constraints, 2);
}

TEST(OcpEvaluatorSetupTest, BoundsAndGroups) {
  auto evaluator = Make(MakeIrregularProblem());
  const ProblemInfo& info = evaluator->info();
  // Entry 0 of the first state is free and keeps its bound. The last entry is
  // fixed by a row, and does not.
  EXPECT_EQ(info.lower[0], -3.0);
  EXPECT_EQ(info.lower[5], -kInfinity);
  EXPECT_EQ(info.point_of_step[1], -1);
  EXPECT_EQ(info.point_of_step[5], 6);
  EXPECT_EQ(info.lower[info.num_steps - 1], -5.0);
  ASSERT_EQ(info.groups.size(), 4);
  EXPECT_EQ(info.groups[0].name, "initial state");
  EXPECT_EQ(info.groups[1].name, "dynamics");
  EXPECT_EQ(info.groups[2].name, "group 0");
  EXPECT_EQ(info.role(0), RowRole::kInitialState);
  EXPECT_EQ(info.role(info.ocp->stages[1].dynamics), RowRole::kDynamics);
  EXPECT_EQ(info.row_type[info.ocp->stages[0].constraints], RowType::kEquality);
  EXPECT_EQ(info.row_type[info.ocp->stages[0].constraints + 1],
            RowType::kInequality);
}

TEST(OcpEvaluatorSetupTest, NewBoundsAndInitialState) {
  auto evaluator = Make(MakeIrregularProblem());
  OcpProblem& problem = *evaluator->ocp_problem();
  static_cast<RandomStage&>(problem.stage(2)).mutable_structure().u_upper[1] =
      9.0;
  Eigen::VectorXd state = problem.initial_state();
  state[6] += 1.0;
  problem.set_initial_state(state);
  const Eigen::VectorXd x = RandomPoint(problem, 1);
  Values before, after;
  ASSERT_TRUE(Make(MakeIrregularProblem())->EvaluateValues(x, &before));
  evaluator->StartSolve();
  EXPECT_EQ(evaluator->info().upper[evaluator->info().ocp->stages[2].u + 1],
            9.0);
  ASSERT_TRUE(evaluator->EvaluateValues(x, &after));
  // The fixed entries are 1, 2, 4 and 5.
  EXPECT_NEAR(after.rows[3], before.rows[3] - 1.0, 1e-14);
}

TEST(OcpEvaluatorSetupTest, OneStageAndNothingElse) {
  OcpProblem problem(Eigen::VectorXd::Zero(2));
  problem.AddStages(RandomStage({Euclidean(2), nullptr, 0, 0, {}, {}}, 1), 1);
  problem.FreeInitialState();
  auto evaluator = Make(std::move(problem));
  EXPECT_EQ(evaluator->info().num_rows, 0);
  const Eigen::Vector2d x(0.1, 0.2);
  Values values;
  EXPECT_TRUE(evaluator->EvaluateValues(x, &values));
  EXPECT_TRUE(evaluator->EvaluateDerivatives(x));
  EXPECT_TRUE(evaluator->EvaluateHessian({}, Eigen::VectorXd()));
}

// Stages take different paths by size and by how many entries are zero.
TEST(OcpEvaluatorSetupTest, GaussNewtonOfSmallAndLargeStages) {
  class Tracking final : public Stage {
   public:
    Tracking(Eigen::MatrixXd jacobian, const Loss& loss)
        : jacobian_(std::move(jacobian)) {
      const Index size = jacobian_.cols();
      structure_.state = Euclidean(size);
      structure_.residuals = {{.name = "plain", .size = size},
                              {.name = "robust", .size = 2, .loss = loss}};
    }
    const StageStructure& structure() const override { return structure_; }
    void Residuals(const StagePoint& at, VectorRef values,
                   MatrixRef* jacobian) override {
      values = jacobian_ * at.x;
      if (jacobian != nullptr) jacobian->dense() = jacobian_;
    }
    std::unique_ptr<Stage> Clone() const override {
      return std::make_unique<Tracking>(*this);
    }

   private:
    StageStructure structure_;
    Eigen::MatrixXd jacobian_;
  };
  const Loss loss = Cauchy{.delta = 3.0, .weight = 2.0};
  for (const auto& [size, sparse] : std::vector<std::pair<Index, bool>>{
           {9, true}, {9, false}, {40, true}, {40, false}}) {
    const Eigen::VectorXd x = 0.1 * Weights(size);
    Eigen::MatrixXd j(size + 2, size);
    for (Index r = 0; r < j.rows(); ++r) {
      for (Index c = 0; c < size; ++c) {
        const bool zero = sparse && c != r % size && c != (3 * r + 5) % size;
        j(r, c) = zero ? 0.0 : std::sin(1.0 + 3.0 * r + 7.0 * c);
      }
    }
    OcpProblem problem(Eigen::VectorXd::Zero(size));
    problem.AddStages(Tracking(j, loss), 1);
    problem.FreeInitialState();
    auto evaluator = Make(std::move(problem));
    ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
    ASSERT_TRUE(evaluator->EvaluateHessian({}, Eigen::VectorXd()));
    const Eigen::MatrixXd tail = j.bottomRows(2);
    const Eigen::VectorXd r = tail * x;
    const GaussNewtonWeight weight =
        EvaluateGaussNewtonWeight(loss, r.squaredNorm());
    const GaussNewtonWeight plain = EvaluateGaussNewtonWeight(Loss(), 1.0);
    const Eigen::VectorXd product = tail.transpose() * r;
    const Eigen::MatrixXd expected =
        plain.first * j.topRows(size).transpose() * j.topRows(size) +
        weight.first * tail.transpose() * tail +
        weight.second * product * product.transpose();
    ExpectNear(evaluator->hessian().ToDense(), expected, 1e-11, "Hessian");
  }
}

TEST(OcpEvaluatorSetupTest, ProbesStayInsideBoundsAndAreCounted) {
  // Undefined outside of [0, 1], and evaluated on the edges. The other control
  // is fixed, which does not keep probes away.
  class Edge final : public Stage {
   public:
    Edge() {
      structure_.state = Euclidean(1);
      structure_.num_controls = 2;
      structure_.num_parameters = 1;
      structure_.u_lower = Eigen::Vector2d(0.0, 0.3);
      structure_.u_upper = Eigen::Vector2d(1.0, 0.3);
      structure_.cost_gradient = DerivativeSource::kFiniteDifference;
      structure_.cost_hessian = DerivativeSource::kFiniteDifference;
    }
    const StageStructure& structure() const override { return structure_; }
    double Cost(const StagePoint& at, VectorRef*) override {
      if (at.u[0] < 0.0 || at.u[0] > 1.0 || at.parameters[0] < 2.0) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      return at.u[0] * at.u[0] * at.parameters[0] + at.x[0] + 3.0 * at.u[1];
    }
    std::unique_ptr<Stage> Clone() const override {
      return std::make_unique<Edge>(*this);
    }

   private:
    StageStructure structure_;
  };
  OcpProblem problem(Eigen::VectorXd::Zero(1));
  problem.AddStages(Edge(), 1);
  problem.SetParameterBounds({.lower = 2.0});
  auto evaluator = Make(std::move(problem));
  for (double u : {0.0, 1e-9, 0.5, 1.0 - 1e-9, 1.0}) {
    const Eigen::Vector4d x(0.0, u, 0.3, 2.0);
    const int before = evaluator->counts().finite_difference_probes;
    ASSERT_TRUE(evaluator->EvaluateDerivatives(x)) << u;
    // Two for x, one or two for u, two for the fixed control, one for p.
    EXPECT_EQ(evaluator->counts().finite_difference_probes - before,
              u == 0.5 ? 7 : 6);
    EXPECT_LT((evaluator->derivatives().gradient -
               Eigen::Vector4d(1.0, 4.0 * u, 3.0, u * u))
                  .norm(),
              1e-6);
    ASSERT_TRUE(evaluator->EvaluateHessian({}, Eigen::VectorXd::Zero(1)));
    EXPECT_NEAR(evaluator->hessian().ToDense()(1, 1), 4.0, 1e-3);
    EXPECT_NEAR(evaluator->hessian().ToDense()(3, 1), 2.0 * u, 1e-3);
  }
  EXPECT_EQ(evaluator->counts().gradient, 0);
  EXPECT_EQ(evaluator->counts().hessian, 0);
}

TEST(OcpEvaluatorSetupTest, AStageWithoutStates) {
  StageBuilder stage(Euclidean(0), 1);
  stage.AddCost("square", Autodiff(1, [](auto&&, auto&& u, auto&& out) {
                  out[0] = u[0] * u[0];
                }));
  OcpProblem problem(Eigen::VectorXd(0));
  problem.AddStage(stage.Build());
  auto evaluator = Make(std::move(problem));
  const Eigen::VectorXd u = Eigen::VectorXd::Constant(1, 3.0);
  Values values;
  ASSERT_TRUE(evaluator->EvaluateValues(u, &values));
  EXPECT_EQ(values.objective, 9.0);
  ASSERT_TRUE(evaluator->EvaluateDerivatives(u));
  EXPECT_EQ(evaluator->derivatives().gradient[0], 6.0);
}

TEST(OcpEvaluatorSetupTest, ExplainsMistakes) {
  OcpProblem problem = MakeIrregularProblem();
  static_cast<RandomStage&>(problem.stage(2))
      .mutable_structure()
      .constraints[0]
      .soft = L1Penalty{};
  auto evaluator = MakeEvaluator(problem.Clone(), {});
  EXPECT_THAT(evaluator.status().message(), HasSubstr("different names"));
  auto flat = AsNlp(OcpProblem(Eigen::VectorXd::Zero(1)));
  EXPECT_THAT(flat->Validate().message(), HasSubstr("no stages"));
  EXPECT_FALSE(MakeEvaluator(std::move(flat), {}).ok());
}

}  // namespace
}  // namespace slop
