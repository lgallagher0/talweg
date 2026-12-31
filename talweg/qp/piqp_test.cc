#include <cmath>
#include <memory>
#include <random>

#include "gtest/gtest.h"
#include "talweg/core/random_test_util.h"
#include "talweg/qp/backends.h"
#include "talweg/qp/qp_backend.h"
#include "talweg/qp/random_qp_test_util.h"

namespace talweg {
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

}  // namespace
}  // namespace talweg
