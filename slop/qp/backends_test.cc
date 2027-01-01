#include "slop/qp/backends.h"

#include <functional>
#include <random>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "slop/core/random_test_util.h"
#include "slop/linalg/solvers.h"
#include "slop/qp/random_qp_test_util.h"

namespace slop {
namespace {

struct Case {
  std::string name;
  std::function<std::unique_ptr<QpBackend>()> make;
  bool sparse;
  bool lp;
  double accuracy;
};

class BackendTest : public testing::TestWithParam<Case> {
 protected:
  void SetUp() override {
    if (GetParam().make() == nullptr) GTEST_SKIP() << "left out of this build";
  }
};

TEST_P(BackendTest, SolvesRandomProblems) {
  std::mt19937 random = SeededRandom(1);
  for (int k = 0; k < 300; ++k) {
    const RandomQpOptions o{.n = 1 + k % 17,
                            .m = (k / 3) % 23,
                            .sparse = GetParam().sparse,
                            .lp = GetParam().lp,
                            .soft = k % 3 == 2,
                            .degenerate = k % 5 == 4};
    RandomQp problem;
    Generate(random, o, &problem);
    auto backend = GetParam().make();
    ASSERT_TRUE(backend->Setup(problem.qp).ok());
    QpResult result;
    backend->Solve(problem.qp, 1e-9, nullptr, &result);
    ASSERT_EQ(result.status, QpStatus::kSolved) << k;
    const QpError error = CheckQp(problem.qp, result);
    EXPECT_LT(error.largest(), GetParam().accuracy)
        << k << " primal " << error.primal << " dual " << error.dual
        << " complementarity " << error.complementarity;
  }
}

// As in a trust region: the same matrices, and bounds that move.
TEST_P(BackendTest, FollowsATrustRegion) {
  std::mt19937 random = SeededRandom(2);
  for (int k = 0; k < 40; ++k) {
    RandomQp problem;
    Generate(random,
             {.n = 12,
              .m = 9,
              .sparse = GetParam().sparse,
              .lp = GetParam().lp,
              .soft = k % 2 == 1},
             &problem);
    auto backend = GetParam().make();
    QpProblem& qp = problem.qp;
    ASSERT_TRUE(backend->Setup(qp).ok());
    QpResult result;
    backend->Solve(qp, 1e-9, nullptr, &result);
    const Eigen::VectorXd center = result.d;
    const Eigen::VectorXd lower = qp.lower, upper = qp.upper;
    int solved = 0;
    for (const double radius : {1.0, 0.5, 0.1, 2.0}) {
      qp.same_matrices = true;
      qp.lower = lower.cwiseMax((center.array() - radius).matrix());
      qp.upper = upper.cwiseMin((center.array() + radius).matrix());
      qp.gradient *= -1.0;
      backend->Solve(qp, 1e-9, &result, &result);
      ASSERT_EQ(result.status, QpStatus::kSolved);
      EXPECT_LT(CheckQp(qp, result).largest(), GetParam().accuracy);
      ++solved;
    }
    EXPECT_EQ(solved, 4);
  }
}

TEST_P(BackendTest, ProvesInfeasibility) {
  std::mt19937 random = SeededRandom(3);
  for (int k = 0; k < 60; ++k) {
    RandomQp problem;
    Generate(random,
             {.n = 6,
              .m = 6,
              .sparse = GetParam().sparse,
              .lp = GetParam().lp,
              .degenerate = true},
             &problem);
    QpProblem& qp = problem.qp;
    // Rows 0 and 1 are a and -2 a.
    qp.row_upper[0] = 1.0;
    qp.row_upper[1] = -2.5;
    if (k % 2 == 1) {
      qp.row_lower[0] = 1.0;
      qp.row_lower[1] = -2.5;
    }
    auto backend = GetParam().make();
    ASSERT_TRUE(backend->Setup(qp).ok());
    QpResult result;
    backend->Solve(qp, 1e-9, nullptr, &result);
    EXPECT_EQ(result.status, QpStatus::kInfeasible) << k;
  }
}

INSTANTIATE_TEST_SUITE_P(
    All, BackendTest,
    testing::Values(Case{"Daqp", MakeDaqp, false, false, 1e-6},
                    Case{"DaqpOnSparse", MakeDaqp, true, false, 1e-6},
                    Case{"PiqpDense", MakePiqp, false, false, 1e-7},
                    Case{"PiqpSparse", MakePiqp, true, false, 1e-7},
                    Case{"InteriorDense",
                         [] { return MakeInteriorQp(MakeDenseLdl(), 1e-9); },
                         false, false, 1e-7},
                    Case{"InteriorSparse",
                         [] { return MakeInteriorQp(MakeMumps(), 1e-9); }, true,
                         false, 1e-7},
                    Case{"Highs", MakeHighs, false, true, 1e-7},
                    Case{"HighsSparse", MakeHighs, true, true, 1e-7}),
    [](const auto& info) { return info.param.name; });

// DAQP leaves the multipliers alone if it fails.
TEST(DaqpTest, AFailureReturnsNoOldMultipliers) {
  StoredMatrix rows = StoredMatrix::Dense(1, 1);
  rows.dense().setOnes();
  QpProblem qp;
  qp.a = &rows;
  qp.diagonal = qp.upper = qp.row_upper = Eigen::VectorXd::Ones(1);
  qp.gradient = Eigen::VectorXd::Constant(1, -5.0);
  qp.lower = qp.row_lower = Eigen::VectorXd::Zero(1);
  auto solver = MakeDaqp();
  ASSERT_TRUE(solver->Setup(qp).ok());
  QpResult result;
  solver->Solve(qp, 1e-9, nullptr, &result);
  ASSERT_EQ(result.status, QpStatus::kSolved);
  ASSERT_GT(result.z[0] + result.y[0], 1.0);
  qp.row_lower[0] = qp.row_upper[0] = 2.0;
  solver->Solve(qp, 1e-9, nullptr, &result);
  ASSERT_EQ(result.status, QpStatus::kInfeasible);
  EXPECT_EQ(result.z[0], 0.0);
  EXPECT_EQ(result.y[0], 0.0);
}

}  // namespace
}  // namespace slop
