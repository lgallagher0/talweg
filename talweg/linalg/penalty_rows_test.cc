// Systems as penalty methods make them: rows with D = 1 / rho for a huge rho,
// more active rows than variables, dependent rows, and an active set that
// changes from one factorization to the next.

#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "Eigen/Dense"
#include "gtest/gtest.h"
#include "talweg/core/random_test_util.h"
#include "talweg/linalg/backends.h"
#include "talweg/linalg/kkt.h"
#include "talweg/linalg/kkt_test_util.h"

namespace talweg {
namespace {

// min 1/2 dx' H dx - g' dx + rho / 2 |J dx - b|^2, H = curvature * I.
struct PenaltySystem {
  PenaltySystem(Index n, Index m, double rho, double row_size, double curvature,
                int num_distinct, unsigned seed) {
    std::mt19937 random = SeededRandom(seed);
    Normal normal;
    SparsityPattern full, diagonal;
    for (Index i = 0; i < m; ++i) {
      for (Index j = 0; j < n; ++j) full.nonzeros.push_back({i, j});
    }
    for (Index j = 0; j < n; ++j) diagonal.nonzeros.push_back({j, j});
    jacobian = StoredMatrix::Sparse(m, n, full);
    hessian = StoredMatrix::Sparse(n, n, diagonal, /*symmetric=*/true);
    MatrixRef j_ref = jacobian.ref();
    j.resize(m, n);
    for (Index i = 0; i < m; ++i) {
      for (Index c = 0; c < n; ++c) {
        j(i, c) = i < num_distinct ? row_size * normal(random)
                                   : j(i % num_distinct, c);
        j_ref(i, c) = j(i, c);
      }
    }
    MatrixRef h_ref = hessian.ref();
    for (Index c = 0; c < n; ++c) h_ref(c, c) = curvature;
    system.hessian = &hessian;
    system.jacobian = &jacobian;
    system.Reset();
    system.d.setConstant(1.0 / rho);
    system.kinds.assign(m, RowKind::kRegularized);
    rhs.resize(n + m);
    for (double& value : rhs) value = normal(random);
  }

  Eigen::MatrixXd j;
  StoredMatrix hessian;
  StoredMatrix jacobian;
  KktSystem system;
  Eigen::VectorXd rhs;
};

class PenaltyRowsTest : public ::testing::TestWithParam<LdlBackend> {};
INSTANTIATE_TEST_SUITE_P(Backends, PenaltyRowsTest,
                         ::testing::Values(LdlBackend::kDense,
                                           LdlBackend::kMumps));

// H is positive definite and D > 0, so this is never singular.
TEST_P(PenaltyRowsTest, MoreActiveRowsThanVariables) {
  for (const double rho : {1e2, 1e5, 1e8, 1e10}) {
    for (const double row_size : {1.0, 1e2, 1e4}) {
      for (const Index m : {6, 12, 40}) {
        SCOPED_TRACE("rho " + std::to_string(rho) + ", rows of size " +
                     std::to_string(row_size) + ", m " + std::to_string(m));
        PenaltySystem test(5, m, rho, row_size, 1.0, static_cast<int>(m), 1);
        const auto solver = *MakeLdl(GetParam());
        ASSERT_TRUE(solver->Analyze(test.system).ok());
        const FactorResult result = solver->Factor(test.system);
        EXPECT_EQ(result.status, FactorStatus::kOk)
            << static_cast<int>(result.status);
        Eigen::MatrixXd v(test.rhs.size(), 1);
        const SolveQuality quality = solver->Solve(test.rhs, v);
        EXPECT_TRUE(quality.accurate) << quality.error;
      }
    }
  }
}

// The same constraint written many times.
TEST_P(PenaltyRowsTest, RepeatedRows) {
  for (const double rho : {1e2, 1e5, 1e8}) {
    for (const Index m : {4, 12, 40}) {
      SCOPED_TRACE("rho " + std::to_string(rho) + ", m " + std::to_string(m));
      PenaltySystem test(10, m, rho, 1.0, 1.0, 2, 2);
      const auto solver = *MakeLdl(GetParam());
      ASSERT_TRUE(solver->Analyze(test.system).ok());
      EXPECT_EQ(solver->Factor(test.system).status, FactorStatus::kOk);
      Eigen::MatrixXd v(test.rhs.size(), 1);
      EXPECT_TRUE(solver->Solve(test.rhs, v).accurate);
    }
  }
}

// Negative curvature that the penalty covers in some directions, or in all.
TEST_P(PenaltyRowsTest, FindsNegativeCurvatureAtHighPenalties) {
  for (const double rho : {1e2, 1e5, 1e8}) {
    for (const double curvature : {-1.0, -1e-4, 1e-4}) {
      SCOPED_TRACE("rho " + std::to_string(rho) + ", curvature " +
                   std::to_string(curvature));
      for (const Index m : {3, 10}) {
        PenaltySystem test(10, m, rho, 1.0, curvature, static_cast<int>(m), 3);
        const auto solver = *MakeLdl(GetParam());
        ASSERT_TRUE(solver->Analyze(test.system).ok());
        // With as many rows as variables, the penalty may cover all of it. That
        // depends on the smallest singular value of the rows.
        const FactorStatus want =
            ClassifyInertia(TrueInertia(test.system), test.system.num_steps(),
                            test.system.num_rows());
        if (m < 10) {
          ASSERT_EQ(want == FactorStatus::kOk, curvature > 0.0);
        }
        EXPECT_EQ(solver->Factor(test.system).status, want);
      }
    }
  }
}

// One analysis, many active sets: always the answer of a fresh solver.
TEST_P(PenaltyRowsTest, ActiveSetsComeAndGo) {
  PenaltySystem test(12, 30, 1e8, 1.0, 1.0, 30, 4);
  const auto solver = *MakeLdl(GetParam());
  ASSERT_TRUE(solver->Analyze(test.system).ok());
  std::mt19937 random = SeededRandom(4);
  for (int round = 0; round < 60; ++round) {
    const double share = (round % 6) / 5.0;  // From none to all.
    for (RowKind& kind : test.system.kinds) {
      kind = UniformReal()(random) < share ? RowKind::kRegularized
                                           : RowKind::kInactive;
    }
    ASSERT_EQ(solver->Factor(test.system).status, FactorStatus::kOk) << round;
    Eigen::MatrixXd v(test.rhs.size(), 1), fresh(test.rhs.size(), 1);
    EXPECT_TRUE(solver->Solve(test.rhs, v).accurate) << round;
    const auto other = MakeReferenceKktSolver();
    other->Factor(test.system);
    other->Solve(test.rhs, fresh);
    EXPECT_LT((v - fresh).lpNorm<Eigen::Infinity>(),
              1e-6 * fresh.lpNorm<Eigen::Infinity>())
        << round;
  }
}

}  // namespace
}  // namespace talweg
