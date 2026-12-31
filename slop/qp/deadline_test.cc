// Every QP solver stops near its deadline, on QPs that take much longer.

#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <random>
#include <string>

#include "gtest/gtest.h"
#include "slop/core/random_test_util.h"
#include "slop/linalg/kkt_test_util.h"
#include "slop/qp/active_set.h"
#include "slop/qp/backends.h"
#include "slop/qp/nonconvex_qp.h"
#include "slop/qp/random_qp_test_util.h"
#include "slop/qp/shifted_qp.h"

namespace slop {
namespace {

using Clock = std::chrono::steady_clock;

struct Case {
  std::string name;
  std::function<std::unique_ptr<QpBackend>()> make;
  Index n;
  bool sparse = false;
  bool lp = false;
  bool indefinite = false;
};

std::vector<Case> Cases() {
  return {
      {.name = "Piqp", .make = MakePiqp, .n = 700},
      {.name = "PiqpSparse", .make = MakePiqp, .n = 500, .sparse = true},
      {.name = "Daqp", .make = MakeDaqp, .n = 700},
      {.name = "Highs", .make = MakeHighs, .n = 700, .lp = true},
      {.name = "Nonconvex",
       .make = [] { return MakeNonconvexQp({}); },
       .n = 300,
       .indefinite = true},
      {.name = "Shifted",
       .make = [] { return std::make_unique<ShiftedQp>(MakePiqp(), Shift{}); },
       .n = 500,
       .sparse = true,
       .indefinite = true},
  };
}

class DeadlineTest : public testing::TestWithParam<Case> {};

TEST_P(DeadlineTest, StopsNearIt) {
  const Case& c = GetParam();
  std::mt19937 random = SeededRandom(1);
  Normal normal;
  const auto noise = [&] { return normal(random); };
  const Eigen::MatrixXd root = Eigen::MatrixXd::NullaryExpr(c.n, c.n, noise);
  Eigen::MatrixXd h = root * root.transpose() / static_cast<double>(c.n);
  if (c.indefinite) h.diagonal().array() -= 1.0;
  const StoredMatrix hessian = Store(h, c.sparse, /*symmetric=*/true);
  const StoredMatrix a =
      Store(Eigen::MatrixXd::NullaryExpr(c.n, c.n, noise), c.sparse, false);
  QpProblem qp;
  qp.hessian = c.lp ? nullptr : &hessian;
  qp.a = &a;
  qp.diagonal.setZero(c.n);
  qp.gradient = Eigen::VectorXd::NullaryExpr(c.n, [&] { return 9 * noise(); });
  qp.lower.setConstant(c.n, -1.0);
  qp.upper.setConstant(c.n, 1.0);
  qp.row_lower.setConstant(c.n, -5.0);
  qp.row_upper.setConstant(c.n, 5.0);
  std::unique_ptr<QpBackend> solver = c.make();
  if (solver == nullptr) GTEST_SKIP() << "left out of this build";
  ASSERT_TRUE(solver->Setup(qp).ok());

  const auto run = [&](double limit, QpResult* result) {
    const Clock::time_point start = Clock::now();
    if (limit < kInfinity) {
      qp.deadline = start + std::chrono::duration_cast<Clock::duration>(
                                std::chrono::duration<double>(limit));
    } else {
      qp.deadline = Clock::time_point::max();
    }
    solver->Solve(qp, 1e-9, nullptr, result);
    return std::chrono::duration<double>(Clock::now() - start).count();
  };
  QpResult result;
  const double limited = run(0.03, &result);
  EXPECT_EQ(result.status, QpStatus::kTimeLimit);
  // Stopping early leaves the solver usable.
  const double full = run(kInfinity, &result);
  EXPECT_EQ(result.status, QpStatus::kSolved);
  EXPECT_LT(limited, 0.5 * full);
  std::printf("%.3f s with a limit of 0.03 s, %.3f s without\n", limited, full);
}

INSTANTIATE_TEST_SUITE_P(All, DeadlineTest, testing::ValuesIn(Cases()),
                         [](const auto& info) { return info.param.name; });

TEST(ActiveSetTest, FactorsNothingAfterTheDeadline) {
  const StoredMatrix rows = StoredMatrix::Dense(0, 2, /*symmetric=*/false);
  QpProblem qp;
  qp.a = &rows;
  qp.diagonal.setOnes(2);
  qp.gradient.setOnes(2);
  qp.lower.setConstant(2, -9.0);
  qp.upper.setConstant(2, 9.0);
  LateKktSolver solver(&qp.deadline);
  KktEqualityStep step;
  step.set_solver(&solver);
  ActiveSet active_set(2, 0, &step);
  active_set.Load(qp, 1e-9);
  QpResult result;
  result.d.setZero(2);
  int steps = 0;
  EXPECT_NE(active_set.Run(9, &result, &steps), QpStatus::kSolved);
  EXPECT_EQ(solver.num_factorizations(), 1);
}

}  // namespace
}  // namespace slop
