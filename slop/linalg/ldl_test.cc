// The LDL solvers against the reference solver, over the test collection.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "slop/core/allocation_test_util.h"
#include "slop/core/random_test_util.h"
#include "slop/linalg/backends.h"
#include "slop/linalg/kkt.h"
#include "slop/linalg/kkt_test_util.h"

namespace slop {
namespace {

constexpr unsigned kSeeds = 4;

std::unique_ptr<KktSolver> Make(LdlBackend backend) {
  auto solver = MakeLdl(backend);
  EXPECT_TRUE(solver.ok()) << solver.status();
  return *std::move(solver);
}

std::string Print(const FactorResult& result) {
  std::string text =
      "status " + std::to_string(static_cast<int>(result.status));
  if (result.inertia.has_value()) {
    text += ", inertia " + std::to_string(result.inertia->positive) + " " +
            std::to_string(result.inertia->negative) + " " +
            std::to_string(result.inertia->zero);
  }
  return text;
}

// Compares statuses, inertias and solutions. Counts regular systems that are
// called singular, and other answers for those too close to tell.
void Compare(TestSystem& test, KktSolver& solver, int* false_singular,
             int* undecided) {
  SCOPED_TRACE(test.name);
  ASSERT_TRUE(solver.Analyze(test.system).ok());
  const auto reference = MakeReferenceKktSolver();
  const Index size = test.rhs.size();
  Eigen::MatrixXd expected(size, 1), actual(size, 1);
  for (double regularization : {0.0, 1e-8}) {
    test.system.dual_regularization = regularization;
    const double margin = InertiaMargin(test.system);
    SCOPED_TRACE("dual_regularization " + std::to_string(regularization) +
                 ", log10 of margin " + std::to_string(std::log10(margin)));
    FactorResult want{FactorStatus::kOk, TrueInertia(test.system)};
    want.status = ClassifyInertia(*want.inertia, test.system.num_steps(),
                                  test.system.num_rows());
    const FactorResult from_reference = reference->Factor(test.system);
    const FactorResult got = solver.Factor(test.system);
    if (margin > 1e-12) EXPECT_EQ(Print(from_reference), Print(want));
    if (margin < 1e-13 && Print(got) != Print(want)) {
      // K has an eigenvalue of about 1e-16, or 0. Changing the entries of K in
      // the last digit can turn one into the other, and factorizations are only
      // exact for a matrix that close. So this has to be rare, not absent.
      ++*undecided;
      continue;
    }
    if (want.status == FactorStatus::kSingular) {
      // With several null vectors, one may be counted with a sign.
      EXPECT_EQ(got.status, FactorStatus::kSingular)
          << Print(want) << "; " << Print(got);
    } else if (margin < 1e-8 && got.status == FactorStatus::kSingular) {
      ++*false_singular;  // The harmless mistake.
      continue;
    } else {
      EXPECT_EQ(Print(got), Print(want));
    }
    if (want.status != FactorStatus::kOk || margin < 1e-12) continue;

    const SolveQuality best = reference->Solve(test.rhs, expected);
    const SolveQuality quality = solver.Solve(test.rhs, actual);
    if (best.accurate) {
      EXPECT_TRUE(quality.accurate) << quality.error;
      if (margin < 1e-7) continue;
      EXPECT_LE((expected - actual).lpNorm<Eigen::Infinity>(),
                1e-8 / margin * expected.lpNorm<Eigen::Infinity>());
    } else {
      EXPECT_LE(quality.error, 2 * best.error);
    }
  }
}

void CompareCollection(KktSolver& solver, bool dense) {
  int false_singular = 0, undecided = 0;
  size_t count = 0;
  for (unsigned seed = 0; seed < kSeeds; ++seed) {
    for (const auto& test : MakeTestCollection(seed, dense, true)) {
      Compare(*test, solver, &false_singular, &undecided);
      ++count;
    }
  }
  EXPECT_LE(false_singular, count / 200);
  EXPECT_LE(undecided, count / 200);
}

TEST(DenseLdlTest, MatchesTheReference) {
  CompareCollection(*Make(LdlBackend::kDense), true);
}

TEST(DenseLdlTest, AcceptsSparseAndOcpLayouts) {
  CompareCollection(*Make(LdlBackend::kDense), false);
}

TEST(MumpsTest, MatchesTheReference) {
  CompareCollection(*Make(LdlBackend::kMumps), false);
}

TEST(MumpsTest, RejectsWhatItCannotDo) {
  std::mt19937 random = SeededRandom(1);
  const auto dense = MakeTestSystem({}, random);
  EXPECT_FALSE(Make(LdlBackend::kMumps)->Analyze(dense->system).ok());
  const auto low_rank =
      MakeTestSystem({.layout = TestLayout::kSparse, .rank = 2}, random);
  EXPECT_FALSE(Make(LdlBackend::kMumps)->Analyze(low_rank->system).ok());
}

// J has the second differences of 2000 variables, so J J' has eigenvalues down
// to 6e-12. That is close to singular, but the inertia is certain.
TEST(MumpsTest, LongChainsAreNotSingular) {
  constexpr Index kRows = 2000;
  SparsityPattern pattern;
  for (Index i = 0; i < kRows; ++i) {
    for (Index j = 0; j < 3; ++j) pattern.nonzeros.emplace_back(i, i + j);
  }
  StoredMatrix jacobian = StoredMatrix::Sparse(kRows, kRows + 2, pattern);
  for (Index p = 0; p < 3 * kRows; ++p) {
    jacobian.values()[p] = p % 3 == 1 ? -2.0 : 1.0;
  }
  KktSystem system;
  system.jacobian = &jacobian;
  system.Reset();
  system.diagonal.setOnes();
  system.kinds.assign(kRows, RowKind::kRegularized);
  system.d.setConstant(1e-14);
  const auto solver = Make(LdlBackend::kMumps);
  ASSERT_TRUE(solver->Analyze(system).ok());
  EXPECT_EQ(solver->Factor(system).status, FactorStatus::kOk);
}

// The analysis plans for the first matrix, whose diagonal is large. That of the
// second is zero, so its pivots are delayed and need more memory.
TEST(MumpsTest, RepeatsNothingWithMoreMemoryAfterTheDeadline) {
  constexpr Index kSide = 40;
  constexpr Index kSize = kSide * kSide;
  std::mt19937 random = SeededRandom(1);
  Normal normal;
  SparsityPattern pattern;
  for (Index i = 0; i < kSize; ++i) {
    pattern.nonzeros.emplace_back(i, i);
    if (i % kSide > 0) pattern.nonzeros.emplace_back(i, i - 1);
    if (i % kSide < kSide - 1) pattern.nonzeros.emplace_back(i, i + 1);
    if (i >= kSide) pattern.nonzeros.emplace_back(i, i - kSide);
    if (i + kSide < kSize) pattern.nonzeros.emplace_back(i, i + kSide);
  }
  StoredMatrix jacobian = StoredMatrix::Sparse(kSize, kSize, pattern);
  for (double& value : jacobian.values()) value = 1e-6 * normal(random);
  KktSystem system;
  system.jacobian = &jacobian;
  system.Reset();
  system.diagonal.setOnes();
  system.kinds.assign(kSize, RowKind::kRegularized);
  system.d.setOnes();
  const auto solver = Make(LdlBackend::kMumps);
  ASSERT_TRUE(solver->Analyze(system).ok());
  ASSERT_EQ(solver->Factor(system).status, FactorStatus::kOk);
  jacobian.values() *= 1e6;
  system.Reset();
  system.deadline = std::chrono::steady_clock::now();
  EXPECT_EQ(solver->Factor(system).status, FactorStatus::kFailed);
  system.deadline = std::chrono::steady_clock::time_point::max();
  EXPECT_NE(solver->Factor(system).status, FactorStatus::kFailed);
}

class EveryLdlTest : public ::testing::TestWithParam<LdlBackend> {
 protected:
  static TestSystemOptions Options() {
    TestSystemOptions options;
    if (GetParam() != LdlBackend::kDense) options.layout = TestLayout::kSparse;
    return options;
  }
};
INSTANTIATE_TEST_SUITE_P(Backends, EveryLdlTest,
                         ::testing::Values(LdlBackend::kDense,
                                           LdlBackend::kMumps));

TEST_P(EveryLdlTest, ReportsBadValues) {
  std::mt19937 random = SeededRandom(1);
  const auto test = MakeTestSystem(Options(), random);
  const auto solver = Make(GetParam());
  ASSERT_TRUE(solver->Analyze(test->system).ok());
  EXPECT_EQ(solver->Factor(test->system).status, FactorStatus::kOk);
  test->hessian.values()[0] = std::nan("");
  EXPECT_EQ(solver->Factor(test->system).status, FactorStatus::kFailed);
  test->hessian.values()[0] = 1.0;
  EXPECT_EQ(solver->Factor(test->system).status, FactorStatus::kOk);
}

TEST_P(EveryLdlTest, FindsContradictoryRows) {
  TestSystemOptions options = Options();
  options.num_dependent_rows = 1;
  for (bool contradictory : {false, true}) {
    std::mt19937 random = SeededRandom(1);
    options.contradictory = contradictory;
    const auto test = MakeTestSystem(options, random);
    const auto solver = Make(GetParam());
    ASSERT_TRUE(solver->Analyze(test->system).ok());
    EXPECT_EQ(solver->Factor(test->system).status, FactorStatus::kSingular);
    test->system.dual_regularization = 1e-8;
    EXPECT_EQ(solver->Factor(test->system).status, FactorStatus::kOk);
    Eigen::MatrixXd v(test->rhs.size(), 1);
    EXPECT_EQ(solver->Solve(test->rhs, v).accurate, !contradictory);
  }
}

TEST_P(EveryLdlTest, SeveralRightHandSides) {
  std::mt19937 random = SeededRandom(3);
  const auto test = MakeTestSystem(Options(), random);
  const auto solver = Make(GetParam());
  ASSERT_TRUE(solver->Analyze(test->system).ok());
  ASSERT_EQ(solver->Factor(test->system).status, FactorStatus::kOk);
  Eigen::MatrixXd rhs(test->rhs.size(), 3);
  rhs << test->rhs, 2.0 * test->rhs, Eigen::VectorXd::Ones(test->rhs.size());
  Eigen::MatrixXd v(rhs.rows(), 3), first(rhs.rows(), 1);
  EXPECT_TRUE(solver->Solve(rhs, v).accurate);
  EXPECT_TRUE(solver->Solve(test->rhs, first).accurate);
  EXPECT_LT((v.col(0) - first).norm(), 1e-9 * first.norm());
  EXPECT_LT((v.col(1) - 2.0 * first).norm(), 1e-9 * first.norm());
}

// Factors and solves the same few systems, several at a time.
void UseSeveralSolvers(LdlBackend backend, TestSystemOptions options,
                       int repeats) {
  std::mt19937 random = SeededRandom(5);
  std::vector<std::unique_ptr<TestSystem>> tests;
  std::vector<std::unique_ptr<KktSolver>> solvers;
  for (Index n : {8, 30, 60}) {
    options.num_steps = n;
    options.num_rows = n / 2;
    tests.push_back(MakeTestSystem(options, random));
    solvers.push_back(Make(backend));
    ASSERT_TRUE(solvers.back()->Analyze(tests.back()->system).ok());
  }
  for (int repeat = 0; repeat < repeats; ++repeat) {
    for (size_t i = 0; i < tests.size(); ++i) {
      ASSERT_EQ(solvers[i]->Factor(tests[i]->system).status, FactorStatus::kOk);
    }
    for (size_t i = 0; i < tests.size(); ++i) {
      Eigen::MatrixXd v(tests[i]->rhs.size(), 1);
      ASSERT_TRUE(solvers[i]->Solve(tests[i]->rhs, v).accurate);
    }
  }
}

TEST_P(EveryLdlTest, SeveralInstancesOnOneThread) {
  UseSeveralSolvers(GetParam(), Options(), 3);
}

TEST_P(EveryLdlTest, SeveralThreads) {
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&] { UseSeveralSolvers(GetParam(), Options(), 50); });
  }
  for (std::thread& thread : threads) thread.join();
}

TEST(DenseLdlTest, DoesNotAllocate) {
  std::mt19937 random = SeededRandom(1);
  const auto test = MakeTestSystem({}, random);
  const auto solver = Make(LdlBackend::kDense);
  ASSERT_TRUE(solver->Analyze(test->system).ok());
  Eigen::MatrixXd rhs = test->rhs, v = rhs;
  solver->Factor(test->system);
  solver->Solve(rhs, v);
  AllowEigenAllocation(false);
  solver->Factor(test->system);
  solver->Solve(rhs, v);
  AllowEigenAllocation(true);
}

}  // namespace
}  // namespace slop
