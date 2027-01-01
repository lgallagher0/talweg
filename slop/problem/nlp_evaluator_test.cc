#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "Eigen/Eigenvalues"
#include "Eigen/LU"
#include "gtest/gtest.h"
#include "slop/core/allocation_test_util.h"
#include "slop/problem/evaluator.h"
#include "slop/problem/test_problems_test_util.h"

namespace slop {
namespace {

std::unique_ptr<Evaluator> Make(std::unique_ptr<Nlp> problem) {
  auto evaluator = MakeEvaluator(std::move(problem), {});
  EXPECT_TRUE(evaluator.ok()) << evaluator.status();
  (*evaluator)->StartSolve();
  return *std::move(evaluator);
}

// Central differences of f and c, for any evaluator.
void ExpectDerivativesMatch(Evaluator& evaluator, const Eigen::VectorXd& x) {
  ASSERT_TRUE(evaluator.EvaluateDerivatives(x));
  const Eigen::VectorXd gradient = evaluator.derivatives().gradient;
  const Eigen::MatrixXd jacobian = evaluator.derivatives().jacobian.ToDense();
  const double h = 1e-6;
  Values plus, minus;
  Eigen::VectorXd point = x;
  for (Index j = 0; j < evaluator.info().num_steps; ++j) {
    Eigen::VectorXd dx = Eigen::VectorXd::Zero(evaluator.info().num_steps);
    dx[j] = h;
    evaluator.Integrate(x, dx, point);
    ASSERT_TRUE(evaluator.EvaluateValues(point, &plus));
    evaluator.Integrate(x, -dx, point);
    ASSERT_TRUE(evaluator.EvaluateValues(point, &minus));
    EXPECT_NEAR(gradient[j], (plus.objective - minus.objective) / (2 * h),
                1e-5 * (1.0 + gradient.norm()));
    EXPECT_LT((jacobian.col(j) - (plus.rows - minus.rows) / (2 * h)).norm(),
              1e-5 * (1.0 + jacobian.norm()));
  }
}

TEST(NlpEvaluatorTest, CallsNewPointOnlyWhenThePointChanges) {
  auto problem = std::make_unique<DiskRosenbrock>();
  DiskRosenbrock& user = *problem;
  auto evaluator = Make(std::move(problem));
  const Eigen::Vector2d a(0.5, 0.25), b(1.0, 1.0);
  Values values;
  ASSERT_TRUE(evaluator->EvaluateValues(a, &values));
  EXPECT_DOUBLE_EQ(values.objective, 0.25);
  ASSERT_TRUE(evaluator->EvaluateDerivatives(a));
  EXPECT_EQ(user.new_points, 1);
  ASSERT_TRUE(evaluator->EvaluateValues(b, &values));
  EXPECT_EQ(user.new_points, 2);
  // The Hessian belongs to the derivatives' point, a.
  ASSERT_TRUE(evaluator->EvaluateHessian({}, Eigen::VectorXd::Zero(1)));
  EXPECT_EQ(user.new_points, 3);
  EXPECT_DOUBLE_EQ(evaluator->hessian().ToDense()(1, 0), -200.0);
  ASSERT_TRUE(evaluator->EvaluateDerivatives(a));
  EXPECT_EQ(user.new_points, 3);

  EXPECT_EQ(evaluator->counts().objective, 2);
  EXPECT_EQ(evaluator->counts().gradient, 2);
  EXPECT_EQ(evaluator->counts().constraints, 2);
  EXPECT_EQ(evaluator->counts().jacobian, 2);
  EXPECT_EQ(evaluator->counts().hessian, 1);
  EXPECT_EQ(evaluator->counts().residuals, 0);

  evaluator->StartSolve();
  EXPECT_EQ(evaluator->counts().objective, 0);
  ASSERT_TRUE(evaluator->EvaluateValues(a, &values));
  EXPECT_EQ(user.new_points, 4);
}

TEST(NlpEvaluatorTest, DerivativesMatchInDenseAndSparseLayouts) {
  const Eigen::Vector2d x(0.3, -0.7);
  auto dense = Make(std::make_unique<DiskRosenbrock>());
  auto sparse = Make(std::make_unique<DiskRosenbrock>(
      SparseLayout{.jacobian = {{{0, 1}, {0, 0}}},
                   .residual_jacobian = {},
                   .hessian = {{{1, 1}, {0, 0}, {1, 0}}}}));
  for (Evaluator* evaluator : {dense.get(), sparse.get()}) {
    ExpectDerivativesMatch(*evaluator, x);
    ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
    ASSERT_TRUE(
        evaluator->EvaluateHessian({}, Eigen::VectorXd::Constant(1, 3.0)));
  }
  EXPECT_EQ(dense->hessian().ToDense(), sparse->hessian().ToDense());
  ExpectDerivativesMatch(*Make(std::make_unique<Hs071>()),
                         Eigen::Vector4d(1.5, 2.0, 3.0, 4.0));
}

TEST(NlpEvaluatorTest, ScalingAppliesToEverything) {
  auto plain = Make(std::make_unique<Hs071>());
  auto scaled = Make(std::make_unique<Hs071>());
  scaled->SetScaling(0.5, Eigen::Vector2d(0.1, 4.0));
  EXPECT_DOUBLE_EQ(scaled->info().row_lower[0], 2.5);
  EXPECT_EQ(scaled->info().row_upper[0], kInfinity);
  EXPECT_DOUBLE_EQ(scaled->info().row_upper[1], 160.0);

  const Eigen::Vector4d x(1.0, 5.0, 5.0, 1.0);
  ExpectDerivativesMatch(*scaled, x);
  ASSERT_TRUE(plain->EvaluateDerivatives(x));
  ASSERT_TRUE(scaled->EvaluateDerivatives(x));
  EXPECT_LT(
      (0.5 * plain->derivatives().gradient - scaled->derivatives().gradient)
          .norm(),
      1e-12);
  // Scaled weights 1 and 1 are weights 0.1 and 4 on the original rows.
  ASSERT_TRUE(
      plain->EvaluateHessian({.objective = 0.5}, Eigen::Vector2d(0.1, 4.0)));
  ASSERT_TRUE(scaled->EvaluateHessian({}, Eigen::Vector2d(1.0, 1.0)));
  EXPECT_LT((plain->hessian().ToDense() - scaled->hessian().ToDense()).norm(),
            1e-12);
}

TEST(NlpEvaluatorTest, FixedVariablesStayAndFreeTheirRows) {
  auto problem = std::make_unique<DiskRosenbrock>(
      SparseLayout{.jacobian = {{{0, 0}}},
                   .residual_jacobian = {},
                   .hessian = {{{0, 0}, {1, 0}, {1, 1}}}});
  problem->mutable_structure().x_lower = Eigen::Vector2d(0.5, -kInfinity);
  problem->mutable_structure().x_upper = Eigen::Vector2d(0.5, kInfinity);
  auto evaluator = MakeEvaluator(std::move(problem), {});
  ASSERT_TRUE(evaluator.ok());
  EXPECT_EQ((*evaluator)->info().num_steps, 2);
  EXPECT_TRUE((*evaluator)->info().fixed[0]);
  EXPECT_FALSE((*evaluator)->info().fixed[1]);
  EXPECT_EQ((*evaluator)->info().row_type[0], RowType::kFree);
}

// Exponential decay fitted to four points, with a robust loss on a group of
// two and least squares on the rest. Every residual depends on its own offset.
class Fit final : public Nlp {
 public:
  explicit Fit(MatrixLayout layout,
               Loss robust = Cauchy{.delta = 0.5, .weight = 2.0},
               std::optional<DerivativeSource> hessian = std::nullopt) {
    structure_.residual_hessian = hessian;
    structure_.num_variables = 3;
    structure_.layout = std::move(layout);
    structure_.residuals = {{"plain", 2, LeastSquares{.weight = 3.0}},
                            {"robust", 2, robust}};
  }
  const NlpStructure& structure() const override { return structure_; }

  void Residuals(const ConstVectorRef& x, VectorRef r,
                 MatrixRef* jacobian) override {
    for (Index i = 0; i < 4; ++i) {
      const double t = 0.5 * static_cast<double>(i);
      const Index last = i < 2 ? 1 : 2;
      const double e = std::exp(-x[last] * t);
      r[i] = x[0] * e - 1.0 / (1.0 + t);
      if (jacobian != nullptr) {
        (*jacobian)(i, 0) = e;
        (*jacobian)(i, last) = -t * x[0] * e;
      }
    }
  }
  void ResidualHessian(const ConstVectorRef& x, const ConstVectorRef& weights,
                       MatrixRef hessian) override {
    for (Index i = 0; i < 4; ++i) {
      const double t = 0.5 * static_cast<double>(i);
      const Index last = i < 2 ? 1 : 2;
      const double e = weights[i] * std::exp(-x[last] * t);
      hessian(last, 0) += -t * e;
      hessian(last, last) += t * t * x[0] * e;
    }
  }

 private:
  NlpStructure structure_;
};

SparseLayout FitLayout() {
  return {
      .jacobian = {},
      .residual_jacobian =
          {{{0, 0}, {0, 1}, {1, 1}, {1, 0}, {2, 0}, {3, 0}, {2, 2}, {3, 2}}},
      .hessian = {},
      .residual_hessian = {{{2, 2}, {1, 0}, {1, 1}, {2, 0}}}};
}

TEST(NlpEvaluatorTest, ResidualsWithLosses) {
  const Eigen::Vector3d x(2.0, 0.3, 0.9);
  auto dense = Make(std::make_unique<Fit>(DenseLayout{}));
  auto sparse = Make(std::make_unique<Fit>(FitLayout()));
  auto ocp = Make(std::make_unique<Fit>(OcpLayout{
      .num_initial_rows = 0,
      .num_parameters = 1,
      .stages = {{.num_states = 1, .num_controls = 1, .num_residuals = 4}}}));
  Eigen::MatrixXd first;
  for (Evaluator* evaluator : {dense.get(), sparse.get(), ocp.get()}) {
    ExpectDerivativesMatch(*evaluator, x);
    ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
    ASSERT_TRUE(evaluator->EvaluateHessian({}, Eigen::VectorXd()));
    const Eigen::MatrixXd h = evaluator->hessian().ToDense();
    if (first.size() == 0) first = h;
    EXPECT_LT((h - first).norm(), 1e-12);
    EXPECT_LT(
        (h.diagonal() - evaluator->derivatives().gauss_newton_diagonal).norm(),
        1e-12);
    EXPECT_GE(h.selfadjointView<Eigen::Lower>().eigenvalues().minCoeff(),
              -1e-12);
    // Not accumulated between calls.
    ASSERT_TRUE(evaluator->EvaluateHessian({}, Eigen::VectorXd()));
    EXPECT_EQ(h, evaluator->hessian().ToDense());
    ASSERT_TRUE(
        evaluator->EvaluateHessian({.objective = 0.0}, Eigen::VectorXd()));
    EXPECT_EQ(evaluator->hessian().ToDense().norm(), 0.0);
  }
}

// With their own second derivatives, the Hessian is that of the objective,
// robust losses included.
TEST(NlpEvaluatorTest, ResidualsWithSecondDerivatives) {
  const Eigen::Vector3d x(2.0, 0.3, 0.9);
  const OcpLayout stage{
      .num_initial_rows = 0,
      .num_parameters = 1,
      .stages = {{.num_states = 1, .num_controls = 1, .num_residuals = 4}}};
  for (const Loss& loss :
       {Loss(LeastSquares{}), Loss(Cauchy{.delta = 0.1, .weight = 2.0}),
        Loss(Huber{.delta = 0.1}), Loss(Tukey{.delta = 2.0})}) {
    for (const MatrixLayout& layout :
         {MatrixLayout(DenseLayout{}), MatrixLayout(FitLayout()),
          MatrixLayout(stage)}) {
      for (const DerivativeSource source :
           {DerivativeSource::kAnalytic, DerivativeSource::kFiniteDifference}) {
        auto evaluator = Make(std::make_unique<Fit>(layout, loss, source));
        evaluator->SetScaling(0.5, Eigen::VectorXd());
        Eigen::Matrix3d expected;
        const double step = 1e-5;
        for (Index j = 0; j < 3; ++j) {
          const Eigen::Vector3d dx = step * Eigen::Vector3d::Unit(j);
          ASSERT_TRUE(evaluator->EvaluateDerivatives(x + dx));
          expected.col(j) = evaluator->derivatives().gradient;
          ASSERT_TRUE(evaluator->EvaluateDerivatives(x - dx));
          expected.col(j) -= evaluator->derivatives().gradient;
        }
        expected /= 2.0 * step;
        ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
        for (int repeat = 0; repeat < 2; ++repeat) {
          ASSERT_TRUE(evaluator->EvaluateHessian({}, Eigen::VectorXd()));
          EXPECT_LT((evaluator->hessian().ToDense() - expected).norm(), 1e-5)
              << evaluator->hessian().ToDense() << "\n\n"
              << expected;
          EXPECT_TRUE(evaluator->has_residual_curvature());
        }
        // Without them, it is what a problem that has none gets.
        auto plain = Make(std::make_unique<Fit>(layout, loss));
        plain->SetScaling(0.5, Eigen::VectorXd());
        ASSERT_TRUE(plain->EvaluateDerivatives(x));
        ASSERT_TRUE(plain->EvaluateHessian({}, Eigen::VectorXd()));
        ASSERT_TRUE(evaluator->EvaluateHessian({.residuals = false},
                                               Eigen::VectorXd()));
        EXPECT_EQ(evaluator->hessian().ToDense(), plain->hessian().ToDense());
        EXPECT_FALSE(evaluator->has_residual_curvature());
      }
    }
  }
}

// The Gauss-Newton matrix by the formula in evaluator.h, group by group.
TEST(NlpEvaluatorTest, GaussNewtonFormula) {
  const Eigen::Vector3d x(2.0, 0.3, 0.9);
  // Mild enough for the second-order term to stay.
  const Loss loss = Cauchy{.delta = 3.0, .weight = 2.0};
  Fit fit(DenseLayout{}, loss);
  Eigen::VectorXd r(4);
  Eigen::MatrixXd j = Eigen::MatrixXd::Zero(4, 3);
  MatrixRef ref(j);
  fit.Residuals(x, r, &ref);
  const Eigen::Vector2d tail = r.tail(2);
  const LossValue rho = EvaluateLoss(loss, tail.squaredNorm());
  ASSERT_LT(rho.second, 0.0);
  const Eigen::Matrix2d middle =
      2.0 * (rho.first * Eigen::Matrix2d::Identity() +
             2.0 * rho.second * tail * tail.transpose());
  ASSERT_GT(middle.determinant(), 0.0);
  const Eigen::MatrixXd expected =
      3.0 * j.topRows(2).transpose() * j.topRows(2) +
      j.bottomRows(2).transpose() * middle * j.bottomRows(2);

  auto evaluator = Make(std::make_unique<Fit>(FitLayout(), loss));
  ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
  ASSERT_TRUE(evaluator->EvaluateHessian({}, Eigen::VectorXd()));
  EXPECT_LT((evaluator->hessian().ToDense() - expected).norm(), 1e-12);
}

TEST(NlpEvaluatorTest, ReportsUndefinedPoints) {
  auto evaluator = Make(std::make_unique<DiskRosenbrock>());
  Values values;
  EXPECT_FALSE(evaluator->EvaluateValues(
      Eigen::Vector2d(std::numeric_limits<double>::quiet_NaN(), 0.0), &values));
}

TEST(NlpEvaluatorTest, RejectsWrongStructure) {
  auto problem = std::make_unique<DiskRosenbrock>();
  problem->mutable_structure().x_lower = Eigen::VectorXd::Zero(3);
  EXPECT_FALSE(MakeEvaluator(std::move(problem), {}).ok());

  problem = std::make_unique<DiskRosenbrock>();
  problem->mutable_structure().constraints[0].lower[0] = 3.0;
  EXPECT_FALSE(MakeEvaluator(std::move(problem), {}).ok());

  // Nobody would evaluate it.
  problem = std::make_unique<DiskRosenbrock>();
  problem->mutable_structure().hessian.reset();
  problem->mutable_structure().constraints[0].hessian =
      DerivativeSource::kAnalytic;
  EXPECT_FALSE(MakeEvaluator(std::move(problem), {}).ok());

  problem = std::make_unique<DiskRosenbrock>(OcpLayout{.stages = {{2, 1}}});
  EXPECT_FALSE(MakeEvaluator(std::move(problem), {}).ok());
}

TEST(NlpEvaluatorTest, DoesNotAllocateOnceSetUp) {
  auto evaluator = Make(std::make_unique<Hs071>());
  const Eigen::VectorXd x = Eigen::Vector4d(1.0, 5.0, 5.0, 1.0);
  const Eigen::VectorXd w = Eigen::Vector2d(1.0, 1.0);
  Values values;
  values.rows.resize(2);
  AllowEigenAllocation(false);
  const bool ok = evaluator->EvaluateValues(x, &values) &&
                  evaluator->EvaluateDerivatives(x) &&
                  evaluator->EvaluateHessian({}, w);
  AllowEigenAllocation(true);
  EXPECT_TRUE(ok);
}

}  // namespace
}  // namespace slop
