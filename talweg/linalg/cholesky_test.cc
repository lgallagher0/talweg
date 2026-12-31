// The solvers without pivoting, and WithLowRank, against the true inertia and
// the reference solver.

#include <memory>
#include <random>
#include <string>
#include <utility>

#include "gtest/gtest.h"
#include "talweg/core/random_test_util.h"
#include "talweg/linalg/backends.h"
#include "talweg/linalg/kkt.h"
#include "talweg/linalg/kkt_test_util.h"

namespace talweg {
namespace {

FactorStatus TrueStatus(const KktSystem& system) {
  return ClassifyInertia(TrueInertia(system), system.num_steps(),
                         system.num_rows());
}

// `solver` may call a system indefinite that is not, but only if some row has a
// small D. It must never miss negative curvature.
void CompareCholesky(KktSolver& solver, bool dense) {
  int tests = 0, rejected = 0, inaccurate = 0, missed = 0;
  for (unsigned seed = 0; seed < 4; ++seed) {
    for (const auto& test : MakeTestCollection(seed, dense, false)) {
      SCOPED_TRACE(test->name);
      const KktSystem& system = test->system;
      ASSERT_TRUE(solver.Analyze(system).ok());
      const FactorResult result = solver.Factor(system);
      const FactorStatus want = TrueStatus(system);
      ++tests;
      if (result.status != FactorStatus::kOk) {
        EXPECT_EQ(result.status, FactorStatus::kWrongInertia);
        rejected += want == FactorStatus::kOk;
        if (want == FactorStatus::kOk && system.d.size() > 0 &&
            system.d.minCoeff() >= 1e-3) {
          EXPECT_LT(InertiaMargin(system), 1e-13);  // Beyond double precision.
        }
        continue;
      }
      if (want != FactorStatus::kOk) {
        // Changing K in the last digit can make it regular.
        EXPECT_LT(InertiaMargin(system), 1e-15);
        ++missed;
        continue;
      }
      Eigen::MatrixXd v(test->rhs.size(), 1), expected = v;
      const auto reference = MakeReferenceKktSolver();
      reference->Factor(system);
      if (reference->Solve(test->rhs, expected).accurate) {
        const SolveQuality quality = solver.Solve(test->rhs, v);
        inaccurate += !quality.accurate;
        if (system.d.size() == 0 || system.d.minCoeff() > 1e-6) {
          EXPECT_LT(quality.error, 1e-8);  // Folding may lose some digits.
        }
      }
    }
  }
  EXPECT_LT(rejected, tests / 50);
  EXPECT_LE(missed, 1);
  // All of these have no Hessian and D from 1e-12, so the condition number of
  // the folded matrix is about 1e12, and as many digits are lost for good. The
  // solver has to say so, as it does. There are 5 of 2700 on average.
  EXPECT_LT(inaccurate, tests / 100);
}

TEST(CholeskyTest, DenseMatchesTheReference) {
  CompareCholesky(**MakeCholesky(CholeskyBackend::kDense), true);
  CompareCholesky(**MakeCholesky(CholeskyBackend::kDense), false);
}

TEST(CholeskyTest, SparseMatchesTheReference) {
  CompareCholesky(**MakeCholesky(CholeskyBackend::kSparse), false);
}

TEST(CholeskyTest, ExactRowsNeedRegularization) {
  std::mt19937 random = SeededRandom(1);
  for (bool dense : {true, false}) {
    const auto test = MakeTestSystem(
        {.layout = dense ? TestLayout::kDense : TestLayout::kSparse,
         .soft_rows = false},
        random);
    const auto solver = *MakeCholesky(dense ? CholeskyBackend::kDense
                                            : CholeskyBackend::kSparse);
    ASSERT_TRUE(solver->Analyze(test->system).ok());
    EXPECT_EQ(solver->Factor(test->system).status, FactorStatus::kSingular);
    Eigen::MatrixXd v(test->rhs.size(), 1);
    EXPECT_FALSE(solver->Solve(test->rhs, v).accurate);  // But no crash.
    EXPECT_TRUE(v.allFinite());
    test->system.dual_regularization = 1e-6;
    EXPECT_EQ(solver->Factor(test->system).status, FactorStatus::kOk);
    EXPECT_TRUE(solver->Solve(test->rhs, v).accurate);
  }
}

void CompareLowRank(LdlBackend backend, TestLayout layout) {
  const auto solver = WithLowRank(*MakeLdl(backend));
  std::mt19937 random = SeededRandom(3);
  int count[4] = {};
  for (int i = 0; i < 300; ++i) {
    SCOPED_TRACE(i);
    TestSystemOptions options;
    options.layout = layout;
    options.num_steps = 6 + i % 30;
    options.num_rows = i % 6;
    options.spread = i % 3 == 0 ? 6.0 : 1.0;
    options.curvature = i % 2 == 0 ? TestSystemOptions::Hessian::kPositive
                                   : TestSystemOptions::Hessian::kIndefinite;
    options.pinned_share = i % 5 == 0 ? 0.2 : 0.0;
    options.inactive_share = 0.2;
    options.rank = 1 + i % 7;
    const auto test = MakeTestSystem(options, random);
    if (i % 4 == 0) test->low_rank.sigma[0] = 0.0;
    const double margin = InertiaMargin(test->system);
    KktSystem without = test->system;
    without.low_rank = nullptr;
    if (margin < 1e-11 || InertiaMargin(without) < 1e-11) continue;

    ASSERT_TRUE(solver->Analyze(test->system).ok());
    const FactorResult result = solver->Factor(test->system);
    ASSERT_TRUE(result.inertia.has_value());
    const Inertia want = TrueInertia(test->system);
    EXPECT_EQ(result.inertia->positive, want.positive);
    EXPECT_EQ(result.inertia->negative, want.negative);
    EXPECT_EQ(result.inertia->zero, want.zero);
    ++count[static_cast<int>(result.status)];
    Eigen::MatrixXd v(test->rhs.size(), 1);
    EXPECT_TRUE(solver->Solve(test->rhs, v).accurate);
  }
  EXPECT_GT(count[static_cast<int>(FactorStatus::kOk)], 50);
  EXPECT_GT(count[static_cast<int>(FactorStatus::kWrongInertia)], 50);
}

TEST(LowRankTest, MatchesTheTrueInertia) {
  CompareLowRank(LdlBackend::kMumps, TestLayout::kSparse);
  CompareLowRank(LdlBackend::kMumps, TestLayout::kOcp);
}

TEST(LowRankTest, DenseNeedsNoWrapper) {
  auto solver = *MakeLdl(LdlBackend::kDense);
  const KktSolver* before = solver.get();
  EXPECT_EQ(WithLowRank(std::move(solver)).get(), before);
  CompareLowRank(LdlBackend::kDense, TestLayout::kDense);
}

// What L-BFGS makes: a multiple of the identity, and no matrix.
TEST(LowRankTest, WorksWithCholesky) {
  std::mt19937 random = SeededRandom(5);
  TestSystemOptions options;
  options.layout = TestLayout::kSparse;
  options.curvature = TestSystemOptions::Hessian::kZero;
  options.exact_rows = false;
  options.rank = 4;
  const auto test = MakeTestSystem(options, random);
  test->system.diagonal.setConstant(2.0);
  test->low_rank.sigma << 1.0, -1e-3, 10.0, 0.0;
  const auto solver = WithLowRank(*MakeCholesky(CholeskyBackend::kSparse));
  ASSERT_TRUE(solver->Analyze(test->system).ok());
  EXPECT_EQ(solver->Factor(test->system).status, FactorStatus::kOk);
  Eigen::MatrixXd v(test->rhs.size(), 1);
  EXPECT_TRUE(solver->Solve(test->rhs, v).accurate);
}

}  // namespace
}  // namespace talweg
