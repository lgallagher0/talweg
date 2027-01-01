#include "slop/qp/nonconvex_qp.h"

#include <random>

#include "gtest/gtest.h"
#include "slop/core/random_test_util.h"
#include "slop/qp/backends.h"
#include "slop/qp/random_qp_test_util.h"

namespace slop {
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

// Stops at zero, as if out of iterations.
class UnfinishedQp final : public QpBackend {
 public:
  absl::Status Setup(const QpProblem&) override { return absl::OkStatus(); }
  void Solve(const QpProblem& qp, double, const QpResult*,
             QpResult* result) override {
    result->status = QpStatus::kIterationLimit;
    result->d = result->z = Eigen::VectorXd::Zero(qp.a->cols());
    result->y = Eigen::VectorXd::Zero(qp.a->rows());
  }
};

// The active-set method finds a minimum from there, if there is one.
TEST(NonconvexQpTest, AnUnfinishedStartIsNotASolution) {
  const StoredMatrix rows = StoredMatrix::Dense(0, 1);
  QpProblem qp;
  qp.a = &rows;
  qp.gradient = Eigen::VectorXd::Ones(1);
  qp.lower = Eigen::VectorXd::Constant(1, -kInfinity);
  qp.upper = Eigen::VectorXd::Constant(1, kInfinity);
  for (const double curvature : {2.0, -2.0}) {
    qp.diagonal = Eigen::VectorXd::Constant(1, curvature);
    NonconvexQp solver(std::make_unique<UnfinishedQp>(), nullptr,
                       {.needs_descent = true});
    ASSERT_TRUE(solver.Setup(qp).ok());
    QpResult result;
    solver.Solve(qp, 1e-9, nullptr, &result);
    if (curvature > 0.0) {
      ASSERT_EQ(result.status, QpStatus::kSolved);
      EXPECT_NEAR(result.d[0], -0.5, 1e-9);
    } else {
      EXPECT_EQ(result.status, QpStatus::kIterationLimit);
    }
  }
}

// The added curvature is the same in other units of d. The active-set method
// stays out of this: its rules depend on the units, which can lead it to
// another local minimum.
TEST(NonconvexQpTest, AddsCurvatureInUnitsOfTypicalSizes) {
  std::mt19937 random = SeededRandom(8);
  // Enough curvature for the convex solver to be accurate.
  const NonconvexQpOptions options{.equality_step = false,
                                   .min_curvature = 0.1};
  for (int k = 0; k < 60; ++k) {
    RandomQp problem;
    Generate(random, {.n = 6, .m = 3, .indefinite = true}, &problem);
    QpProblem qp = problem.qp;
    qp.lower = qp.lower.cwiseMax(-10.0);
    qp.upper = qp.upper.cwiseMin(10.0);
    auto solver = MakeNonconvexQp(options);
    ASSERT_TRUE(solver->Setup(qp).ok());
    QpResult expected, result;
    solver->Solve(qp, 1e-9, nullptr, &expected);

    Eigen::VectorXd sizes(6);
    sizes << 1024.0, 1.0, 1.0, 0.125, 1.0, 64.0;
    const Eigen::VectorXd inverse = sizes.cwiseInverse();
    qp.step_size = sizes;
    StoredMatrix hessian = StoredMatrix::Dense(6, 6, /*symmetric=*/true);
    hessian.dense() =
        inverse.asDiagonal() * qp.hessian->dense() * inverse.asDiagonal();
    StoredMatrix a = StoredMatrix::Dense(3, 6);
    a.dense() = qp.a->dense() * inverse.asDiagonal();
    qp.hessian = &hessian;
    qp.a = &a;
    qp.diagonal.array() *= inverse.array().square();
    qp.gradient.array() *= inverse.array();
    qp.lower.array() *= sizes.array();
    qp.upper.array() *= sizes.array();
    auto other = MakeNonconvexQp(options);
    ASSERT_TRUE(other->Setup(qp).ok());
    other->Solve(qp, 1e-9, nullptr, &result);
    ASSERT_EQ(result.status, expected.status) << k;
    EXPECT_NEAR(other->shift(), solver->shift(), 1e-9) << k;
    EXPECT_LT((result.d.cwiseProduct(inverse) - expected.d).norm(), 1e-7) << k;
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
}  // namespace slop
