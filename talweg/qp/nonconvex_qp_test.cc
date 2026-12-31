#include "talweg/qp/nonconvex_qp.h"

#include <random>

#include "gtest/gtest.h"
#include "talweg/core/random_test_util.h"
#include "talweg/qp/backends.h"
#include "talweg/qp/random_qp_test_util.h"

namespace talweg {
namespace {

// The objective is no lower at feasible points nearby. Hard rows only.
void ExpectLocalMinimum(const QpProblem& qp, const QpResult& result,
                        std::mt19937& random, int k) {
  Normal normal;
  const double value = QpObjective(qp, result.d);
  auto projector = MakePiqp();
  QpProblem nearest = qp;
  const StoredMatrix zero =
      StoredMatrix::Dense(qp.a->cols(), qp.a->cols(), true);
  nearest.hessian = &zero;
  nearest.diagonal.setOnes();
  ASSERT_TRUE(projector->Setup(nearest).ok());
  for (int trial = 0; trial < 5; ++trial) {
    nearest.gradient = -result.d;
    for (double& v : nearest.gradient) v += 1e-2 * normal(random);
    nearest.same_matrices = trial > 0;
    QpResult other;
    projector->Solve(nearest, 1e-10, nullptr, &other);
    if (other.status != QpStatus::kSolved) continue;
    EXPECT_GE(QpObjective(qp, other.d), value - 1e-7) << k;
  }
}

TEST(NonconvexQpTest, FindsLocalMinima) {
  std::mt19937 random = SeededRandom(5);
  int first_convex = 0, second_convex = 0;
  for (int k = 0; k < 600; ++k) {
    const RandomQpOptions o{.n = 1 + k % 19,
                            .m = (k / 3) % 23,
                            .sparse = k % 4 == 1,
                            .soft = k % 3 == 2,
                            .indefinite = k % 7 != 0,
                            .degenerate = k % 5 == 4};
    RandomQp problem;
    Generate(random, o, &problem);
    QpProblem& qp = problem.qp;
    // Every indefinite QP needs bounds, such as a trust region.
    qp.lower = qp.lower.cwiseMax(-10.0);
    qp.upper = qp.upper.cwiseMin(10.0);
    auto solver = MakeNonconvexQp({});
    ASSERT_TRUE(solver->Setup(qp).ok());
    QpResult result;
    solver->Solve(qp, 1e-9, nullptr, &result);
    ASSERT_EQ(result.status, QpStatus::kSolved) << k;
    const QpError error = CheckQp(qp, result);
    EXPECT_LT(error.largest(), 1e-6)
        << k << " primal " << error.primal << " dual " << error.dual
        << " complementarity " << error.complementarity;
    if (!o.soft) ExpectLocalMinimum(qp, result, random, k);
    first_convex += solver->used_convex_solver();

    // Again, a little different.
    const Eigen::VectorXd before = result.d;
    qp.gradient *= 1.0 + 1e-6;
    solver->Solve(qp, 1e-9, &result, &result);
    ASSERT_EQ(result.status, QpStatus::kSolved);
    EXPECT_LT(CheckQp(qp, result).largest(), 1e-6) << k;
    EXPECT_LT((result.d - before).norm(), 1e-2) << k;
    second_convex += solver->used_convex_solver();
  }
  EXPECT_EQ(first_convex, 600);
  EXPECT_LT(second_convex, 60);
}

// Copies of equality rows, off by rounding error or by a real contradiction.
TEST(NonconvexQpTest, RedundantEqualities) {
  std::mt19937 random = SeededRandom(7);
  Normal normal;
  for (int k = 0; k < 60; ++k) {
    RandomQp problem;
    Generate(random, {.n = 8, .m = 6, .indefinite = k % 2 == 0}, &problem);
    QpProblem& qp = problem.qp;
    qp.lower.setConstant(-10.0);
    qp.upper.setConstant(10.0);
    Eigen::VectorXd inside(8);
    for (double& v : inside) v = normal(random);
    auto a = problem.a.dense();
    a.row(4) = a.row(0) + a.row(1);
    a.row(5) = -3.0 * a.row(2);
    qp.row_lower = a * inside;
    qp.row_lower[4] += 1e-13;
    if (k % 3 == 0) qp.row_lower[5] += 1e-3;
    qp.row_upper = qp.row_lower;
    auto solver = MakeNonconvexQp({});
    ASSERT_TRUE(solver->Setup(qp).ok());
    QpResult result;
    solver->Solve(qp, 1e-9, nullptr, &result);
    if (k % 3 == 0) {
      EXPECT_EQ(result.status, QpStatus::kInfeasible) << k;
    } else {
      ASSERT_EQ(result.status, QpStatus::kSolved) << k;
      EXPECT_LT(CheckQp(qp, result).largest(), 1e-6) << k;
    }
  }
}

TEST(NonconvexQpTest, HessianZero) {
  std::mt19937 random = SeededRandom(6);
  for (int k = 0; k < 100; ++k) {
    RandomQp problem;
    Generate(random, {.n = 9, .m = 7, .lp = true, .soft = k % 2 == 0},
             &problem);
    auto solver = MakeNonconvexQp({});
    ASSERT_TRUE(solver->Setup(problem.qp).ok());
    QpResult result;
    solver->Solve(problem.qp, 1e-9, nullptr, &result);
    ASSERT_EQ(result.status, QpStatus::kSolved);
    EXPECT_LT(CheckQp(problem.qp, result).largest(), 1e-6) << k;
  }
}

}  // namespace
}  // namespace talweg
