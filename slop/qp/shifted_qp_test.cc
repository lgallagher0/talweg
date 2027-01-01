#include "slop/qp/shifted_qp.h"

#include <random>

#include "gtest/gtest.h"
#include "slop/linalg/solvers.h"
#include "slop/qp/active_set.h"
#include "slop/qp/backends.h"
#include "slop/qp/random_qp_test_util.h"

namespace slop {
namespace {

// A QP in two variables, inside a box.
struct Box {
  StoredMatrix hessian = StoredMatrix::Dense(2, 2, /*symmetric=*/true);
  StoredMatrix a = StoredMatrix::Dense(1, 2, /*symmetric=*/false);
  QpProblem qp;
  Box() {
    hessian.dense().setZero();
    a.dense().setZero();
    qp.hessian = &hessian;
    qp.a = &a;
    qp.diagonal = qp.gradient = Eigen::Vector2d::Zero();
    qp.lower = Eigen::Vector2d::Constant(-10.0);
    qp.upper = Eigen::Vector2d::Constant(10.0);
    qp.row_lower = Eigen::VectorXd::Constant(1, -kInfinity);
    qp.row_upper = Eigen::VectorXd::Constant(1, kInfinity);
  }
};

// A trust region calls again with the same matrices after any failure. The
// convex solver has not seen them then.
TEST(ShiftedQpTest, DoesNotReuseOlderMatricesAfterAFailedShift) {
  Box box;
  QpProblem& qp = box.qp;
  ShiftedQp solver(MakePiqp(), Shift{.max = 1.0});
  box.hessian.dense().diagonal() << 1.0, 1.0;
  qp.gradient << -1.0, -1.0;
  ASSERT_TRUE(solver.Setup(qp).ok());
  QpResult result;
  solver.Solve(qp, 1e-9, nullptr, &result);
  ASSERT_EQ(result.status, QpStatus::kSolved);

  box.hessian.dense().diagonal() << 1.0, -100.0;
  solver.Solve(qp, 1e-9, nullptr, &result);
  ASSERT_EQ(result.status, QpStatus::kFailed);
  qp.same_matrices = true;
  qp.lower /= 2.0;
  qp.upper /= 2.0;
  solver.Solve(qp, 1e-9, nullptr, &result);
  EXPECT_EQ(result.status, QpStatus::kFailed);
}

// Far from a solution, rounding can make the two bounds of a range equal. That
// must not turn it into an equation for good.
TEST(ShiftedQpTest, RowsMayStopBeingEqualities) {
  for (const bool starts_equal : {true, false}) {
    Box box;
    QpProblem& qp = box.qp;
    box.hessian.dense().diagonal() << 1.0, 1.0;
    box.a.dense() << 1.0, 1.0;
    qp.gradient << -1.0, -1.0;  // Without the row, d = (1, 1).
    const auto set_row = [&](bool equal) {
      qp.row_lower[0] = 0.0;
      qp.row_upper[0] = equal ? 0.0 : 9.0;
    };
    ShiftedQp solver(MakePiqp(), Shift{});
    std::unique_ptr<KktSolver> kkt = MakeReferenceKktSolver();
    KktSystem system;
    system.hessian = &box.hessian;
    system.jacobian = &box.a;
    system.Reset();
    ASSERT_TRUE(kkt->Analyze(system).ok());
    solver.set_kkt_solver(kkt.get());
    set_row(starts_equal);
    ASSERT_TRUE(solver.Setup(qp).ok());
    for (const bool equal : {starts_equal, !starts_equal, starts_equal}) {
      set_row(equal);
      QpResult result;
      solver.Solve(qp, 1e-9, nullptr, &result);
      ASSERT_EQ(result.status, QpStatus::kSolved);
      EXPECT_LT(CheckQp(qp, result).largest(), 1e-7);
      EXPECT_NEAR(result.d[0], equal ? 0.0 : 1.0, 1e-7);
    }
  }
}

// Rows of ones, each over its own block of variables. The Hessian is negative
// along one variable of each block, but positive where the rows are zero.
struct Blocks {
  StoredMatrix hessian;
  StoredMatrix a;
  QpProblem qp;
  std::unique_ptr<KktSolver> kkt = MakeMumps();
  Blocks(Index count, Index size) {
    const Index n = count * size;
    SparsityPattern diagonal, rows;
    for (Index j = 0; j < n; ++j) {
      diagonal.nonzeros.emplace_back(j, j);
      rows.nonzeros.emplace_back(j / size, j);
    }
    hessian = StoredMatrix::Sparse(n, n, diagonal, /*symmetric=*/true);
    a = StoredMatrix::Sparse(count, n, rows, /*symmetric=*/false);
    a.values().setOnes();
    for (Index j = 0; j < n; ++j) {
      hessian.values()[j] = j % size == 0 ? -0.1 / size : 1.0;
    }
    qp.hessian = &hessian;
    qp.a = &a;
    qp.diagonal = qp.gradient = Eigen::VectorXd::Zero(n);
    qp.gradient[1] = 1.0;
    qp.lower = Eigen::VectorXd::Constant(n, -10.0);
    qp.upper = -qp.lower;
    qp.row_lower = qp.row_upper = Eigen::VectorXd::Zero(count);
    KktSystem system;
    system.hessian = &hessian;
    system.jacobian = &a;
    system.Reset();
    EXPECT_TRUE(kkt->Analyze(system).ok());
  }
};

TEST(ShiftedQpTest, NeedsNoShiftIfRowsRemoveNegativeCurvature) {
  Blocks blocks(50, 40);
  ShiftedQp solver(MakePiqp(), Shift{});
  solver.set_kkt_solver(blocks.kkt.get());
  ASSERT_TRUE(solver.Setup(blocks.qp).ok());
  QpResult result;
  solver.Solve(blocks.qp, 1e-9, nullptr, &result);
  EXPECT_EQ(result.status, QpStatus::kSolved);
  EXPECT_EQ(solver.shift(), 0.0);
  EXPECT_LT(CheckQp(blocks.qp, result).largest(), 1e-6);
}

// The product of a dense row with itself would have 5e7 entries.
TEST(ShiftedQpTest, DenseRowsDoNotFillTheHessian) {
  Blocks blocks(1, 10000);
  ShiftedQp solver(MakePiqp(), Shift{});
  solver.set_kkt_solver(blocks.kkt.get());
  ASSERT_TRUE(solver.Setup(blocks.qp).ok());
  QpResult result;
  solver.Solve(blocks.qp, 1e-9, nullptr, &result);
  EXPECT_EQ(result.status, QpStatus::kSolved);
  EXPECT_GT(solver.shift(), 0.0);
  EXPECT_NEAR(result.d.sum(), 0.0, 1e-6);
}

// A chain of double wells between bounds, without rows.
struct Chain {
  StoredMatrix hessian;
  StoredMatrix a;
  QpProblem qp;
  Chain(Index n, double diagonal, double gradient) {
    SparsityPattern pattern;
    for (Index j = 0; j < n; ++j) {
      pattern.nonzeros.emplace_back(j, j);
      if (j > 0) pattern.nonzeros.emplace_back(j, j - 1);
    }
    hessian = StoredMatrix::Sparse(n, n, pattern, /*symmetric=*/true);
    a = StoredMatrix::Sparse(0, n, {}, /*symmetric=*/false);
    for (Index p = 0; p < hessian.values().size(); ++p) {
      const auto& [row, col] = pattern.nonzeros[p];
      hessian.values()[p] = row == col ? diagonal : 0.1;
    }
    qp.hessian = &hessian;
    qp.a = &a;
    qp.diagonal = Eigen::VectorXd::Zero(n);
    qp.gradient = Eigen::VectorXd::Constant(n, gradient);
    qp.lower = Eigen::VectorXd::Constant(n, -1.0);
    qp.upper = -qp.lower;
    qp.row_lower = qp.row_upper = Eigen::VectorXd::Zero(0);
  }
};

// The first QP of DQRTIC: the sum of (x_j - j)^4 around x = 1.
TEST(ShiftedQpTest, LargeGradients) {
  constexpr Index kSize = 1000;
  Chain chain(kSize, 0.0, 0.0);
  chain.hessian.values().setZero();
  for (Index j = 0; j < kSize; ++j) {
    const double distance = static_cast<double>(j);
    chain.qp.diagonal[j] = 12.0 * distance * distance;
    chain.qp.gradient[j] = -4.0 * distance * distance * distance;
  }
  chain.qp.lower.setConstant(-10.0);
  chain.qp.upper.setConstant(10.0);
  ShiftedQp solver(MakePiqp(), Shift{});
  ASSERT_TRUE(solver.Setup(chain.qp).ok());
  QpResult result;
  solver.Solve(chain.qp, 1e-9, nullptr, &result);
  EXPECT_EQ(result.status, QpStatus::kSolved);
  EXPECT_LT(CheckQp(chain.qp, result).dual, 10.0);  // Of 4e9.
}

TEST(ShiftedQpTest, NoShiftForZeroCurvature) {
  Chain chain(500, 0.0, 1.0);
  chain.hessian.values().setZero();
  chain.hessian.values()[0] = 1.0;
  ShiftedQp solver(MakePiqp(), Shift{});
  ASSERT_TRUE(solver.Setup(chain.qp).ok());
  QpResult result;
  solver.Solve(chain.qp, 1e-9, nullptr, &result);
  EXPECT_EQ(result.status, QpStatus::kSolved);
  EXPECT_EQ(solver.shift(), 0.0);
}

// The least eigenvalue is just above -3.2.
TEST(ShiftedQpTest, ShiftIsNotMuchTooLarge) {
  Chain chain(500, -3.0, 1.0);
  ShiftedQp solver(MakePiqp(), Shift{});
  ASSERT_TRUE(solver.Setup(chain.qp).ok());
  QpResult result;
  solver.Solve(chain.qp, 1e-9, nullptr, &result);
  EXPECT_EQ(result.status, QpStatus::kSolved);
  EXPECT_LE(solver.shift(), 4.0 * 3.2);
}

// In units of the typical sizes, both variables have the same curvature and
// gradient, and so the same step.
TEST(ShiftedQpTest, ShiftFollowsTheSizesOfVariables) {
  Box box;
  QpProblem& qp = box.qp;
  const Eigen::Vector2d sizes(1.0, 1000.0);
  qp.step_size = sizes;
  box.hessian.dense().diagonal() = -sizes.array().square().inverse();
  qp.gradient = -1e-3 * sizes.cwiseInverse();
  qp.lower = -sizes;
  qp.upper = sizes;
  ShiftedQp solver(MakePiqp(), Shift{});
  ASSERT_TRUE(solver.Setup(qp).ok());
  QpResult result;
  solver.Solve(qp, 1e-9, nullptr, &result);
  ASSERT_EQ(result.status, QpStatus::kSolved);
  EXPECT_GT(solver.shift(), 1.0);
  EXPECT_LT(result.d[0], 0.5);
  EXPECT_NEAR(result.d[1] / 1000.0, result.d[0], 1e-3 * result.d[0]);
}

// A search starts from the last shift, but not from that of another solve.
TEST(ShiftedQpTest, ResetForgetsTheLastShift) {
  Chain hard(500, -300.0, 1.0);
  Chain easy(500, -3.0, 1.0);
  ShiftedQp used(MakePiqp(), Shift{});
  ShiftedQp fresh(MakePiqp(), Shift{});
  ASSERT_TRUE(used.Setup(hard.qp).ok());
  ASSERT_TRUE(fresh.Setup(easy.qp).ok());
  QpResult result, expected;
  used.Solve(hard.qp, 1e-9, nullptr, &result);
  used.Reset();
  used.Solve(easy.qp, 1e-9, nullptr, &result);
  fresh.Solve(easy.qp, 1e-9, nullptr, &expected);
  EXPECT_EQ(used.shift(), fresh.shift());
  EXPECT_TRUE(result.d == expected.d);
}

// Every variable ends at a bound. One bound per factorization would take 500.
TEST(KktEqualityStepTest, FollowsNegativeCurvatureToManyBounds) {
  Chain chain(500, -3.0, 0.01);
  const std::unique_ptr<KktSolver> kkt = MakeMumps();
  KktSystem system;
  system.hessian = &chain.hessian;
  system.jacobian = &chain.a;
  system.Reset();
  ASSERT_TRUE(kkt->Analyze(system).ok());
  KktEqualityStep step;
  step.set_solver(kkt.get());
  ActiveSet active_set(500, 0, &step);
  active_set.Load(chain.qp, 1e-9);
  QpResult result{.d = Eigen::VectorXd::Zero(500),
                  .y = Eigen::VectorXd::Zero(0),
                  .z = Eigen::VectorXd::Zero(500)};
  active_set.Guess(result, /*prune=*/false);
  int steps = 0;
  EXPECT_EQ(active_set.Run(50, &result, &steps), QpStatus::kSolved);
  EXPECT_LT(CheckQp(chain.qp, result).largest(), 1e-7);
  EXPECT_EQ(result.d.cwiseAbs().minCoeff(), 1.0);
}

}  // namespace
}  // namespace slop
