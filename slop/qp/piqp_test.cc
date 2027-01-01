#include <cmath>
#include <memory>
#include <random>

#include "gtest/gtest.h"
#include "slop/core/random_test_util.h"
#include "slop/qp/backends.h"
#include "slop/qp/qp_backend.h"
#include "slop/qp/random_qp_test_util.h"

namespace slop {
namespace {

// Solves a QP over the dynamics x' = A x + B u of a chain of systems. As from
// ShiftedQp, `weight` times the square of the equations is in the Hessian.
// `stiffness` is the ratio of their sizes.
QpResult SolveChain(double stiffness, double weight) {
  constexpr int kStages = 30;
  constexpr Index kStates = 12;
  constexpr Index kControls = 4;
  constexpr Index kBlock = kStates + kControls;
  constexpr Index kSize = kBlock * kStages;
  std::mt19937 random = SeededRandom(3);
  Normal normal;
  Eigen::MatrixXd a = Eigen::MatrixXd::Zero(kStates * kStages, kSize);
  Eigen::VectorXd c(a.rows());
  Eigen::VectorXd h = Eigen::VectorXd::Ones(kSize);
  for (int k = 0; k < kStages; ++k) {
    const Index controls = k * kBlock;
    for (Index i = 0; i < kStates; ++i) {
      const double scale =
          std::pow(stiffness, static_cast<double>(i) / (kStates - 1));
      const Index row = k * kStates + i;
      a(row, controls + kControls + i) = -1.0;
      for (Index j = 0; j < kControls; ++j) {
        a(row, controls + j) = scale * normal(random);
      }
      for (Index j = 0; k > 0 && j < kStates; ++j) {
        a(row, controls - kStates + j) = scale * normal(random) / 9.0;
      }
      c[row] = 0.1 * normal(random);
    }
    h.segment(controls, kControls).setConstant(1e-3);
  }
  Eigen::MatrixXd square = weight * a.transpose() * a;
  square.diagonal() += h;
  const StoredMatrix hessian =
      Store(square, /*sparse=*/true, /*symmetric=*/true);
  const StoredMatrix rows = Store(a, /*sparse=*/true, /*symmetric=*/false);
  QpProblem qp;
  qp.hessian = &hessian;
  qp.a = &rows;
  qp.diagonal.setZero(kSize);
  qp.gradient =
      Eigen::VectorXd::NullaryExpr(kSize, [&] { return normal(random); });
  qp.lower.setConstant(kSize, -100.0);
  qp.upper.setConstant(kSize, 100.0);
  qp.row_lower = c;
  qp.row_upper = c;
  const std::unique_ptr<QpBackend> solver = MakePiqp();
  EXPECT_TRUE(solver->Setup(qp).ok());
  QpResult result;
  solver->Solve(qp, 1e-8, nullptr, &result);
  EXPECT_LT((a * result.d - c).lpNorm<Eigen::Infinity>(), 1e-7);
  return result;
}

// Without refinement of its linear solves, PIQP needs 83 iterations for the
// first and reaches its limit of 250 on the second.
TEST(PiqpTest, RefinesInaccurateSteps) {
  for (const auto& [stiffness, weight] : {std::pair(1e2, 1e3), {1.0, 1e5}}) {
    const QpResult result = SolveChain(stiffness, weight);
    EXPECT_EQ(result.status, QpStatus::kSolved);
    EXPECT_LT(result.iterations, 30);
  }
}

// If every row is soft, there always is a solution. With its default test, PIQP
// calls some of these infeasible, misled by the multipliers of the fixed
// variable. It may end at its iteration limit, as long as SQP can use the
// result.
TEST(PiqpTest, SoftRowsAreNeverInfeasible) {
  constexpr Index kSize = 6;
  std::mt19937 random = SeededRandom(5);
  Normal normal;
  const auto noise = [&] { return normal(random); };
  const StoredMatrix hessian =
      Store(Eigen::MatrixXd::Zero(kSize, kSize), /*sparse=*/true,
            /*symmetric=*/true);
  for (int k = 0; k < 200; ++k) {
    const StoredMatrix rows =
        Store(Eigen::MatrixXd::NullaryExpr(kSize, kSize, noise),
              /*sparse=*/true, /*symmetric=*/false);
    QpProblem qp;
    qp.hessian = &hessian;
    qp.a = &rows;
    qp.diagonal.setConstant(kSize, 1e-8);
    qp.gradient.setZero(kSize);
    qp.lower.setConstant(kSize, -1e3);
    qp.upper.setConstant(kSize, 1e3);
    qp.lower[0] = qp.upper[0] = 0.0;
    qp.row_lower = 100.0 * Eigen::VectorXd::NullaryExpr(kSize, noise);
    qp.row_upper = qp.row_lower;
    for (Index i = 1; i < kSize; i += 2) qp.row_upper[i] = kInfinity;
    qp.row_weight.setOnes(kSize);
    const std::unique_ptr<QpBackend> solver = MakePiqp();
    ASSERT_TRUE(solver->Setup(qp).ok());
    QpResult result;
    solver->Solve(qp, 1e-9, nullptr, &result);
    EXPECT_TRUE(result.status == QpStatus::kSolved ||
                result.status == QpStatus::kIterationLimit)
        << k << ": " << static_cast<int>(result.status);
    EXPECT_LE(CheckQp(qp, result).largest(), kUsableQpError) << k;
  }
}

// Minimizes |d - 1|^2 / 2 with d0 + d1 <= 1. The lower limit of the row means
// that there is none, as 1e20 does in other solvers.
TEST(PiqpTest, HugeLimitsAreInfinite) {
  for (const bool sparse : {true, false}) {
    const StoredMatrix hessian = Store(Eigen::MatrixXd::Identity(2, 2), sparse,
                                       /*symmetric=*/true);
    const StoredMatrix row = Store(Eigen::RowVector2d(1.0, 1.0), sparse,
                                   /*symmetric=*/false);
    QpProblem qp;
    qp.hessian = &hessian;
    qp.a = &row;
    qp.diagonal.setZero(2);
    qp.gradient.setConstant(2, -1.0);
    qp.lower.setConstant(2, -10.0);
    qp.upper.setConstant(2, 10.0);
    qp.row_lower.setConstant(1, -1e20);
    qp.row_upper.setConstant(1, 1.0);
    const std::unique_ptr<QpBackend> solver = MakePiqp();
    ASSERT_TRUE(solver->Setup(qp).ok());
    QpResult result;
    solver->Solve(qp, 1e-9, nullptr, &result);
    EXPECT_EQ(result.status, QpStatus::kSolved);
    EXPECT_NEAR(result.d[0], 0.5, 1e-7);
  }
}

// Reset() leaves nothing behind: neither the scaling of earlier matrices nor
// rows that had bounds then.
TEST(PiqpTest, ResetForgetsEarlierProblems) {
  constexpr Index kSize = 6;
  std::mt19937 random = SeededRandom(7);
  Normal normal;
  const auto noise = [&] { return normal(random); };
  const std::unique_ptr<QpBackend> reused = MakePiqp();
  for (int k = 0; k < 20; ++k) {
    const bool sparse = k >= 10;
    const Eigen::MatrixXd root =
        Eigen::MatrixXd::NullaryExpr(kSize, kSize, noise);
    const StoredMatrix hessian =
        Store(root * root.transpose(), sparse, /*symmetric=*/true);
    const StoredMatrix rows =
        Store(Eigen::MatrixXd::NullaryExpr(4, kSize, noise), sparse,
              /*symmetric=*/false);
    QpProblem qp;
    qp.hessian = &hessian;
    qp.a = &rows;
    qp.diagonal.setConstant(kSize, 0.1);
    qp.gradient = Eigen::VectorXd::NullaryExpr(kSize, noise);
    qp.lower.setConstant(kSize, -1.0);
    qp.upper.setConstant(kSize, 1.0);
    qp.row_lower.setConstant(4, -kInfinity);
    qp.row_upper.setConstant(4, 0.1);
    if (k % 2 == 1) qp.row_upper[1] = kInfinity;
    const std::unique_ptr<QpBackend> fresh = MakePiqp();
    ASSERT_TRUE(fresh->Setup(qp).ok());
    if (k == 0) {
      ASSERT_TRUE(reused->Setup(qp).ok());
    }
    reused->Reset();
    QpResult expected, result;
    fresh->Solve(qp, 1e-9, nullptr, &expected);
    reused->Solve(qp, 1e-9, nullptr, &result);
    ASSERT_EQ(expected.status, QpStatus::kSolved);
    EXPECT_TRUE(result.d == expected.d && result.y == expected.y &&
                result.z == expected.z)
        << k << ": " << (result.d - expected.d).norm();
  }
}

}  // namespace
}  // namespace slop
