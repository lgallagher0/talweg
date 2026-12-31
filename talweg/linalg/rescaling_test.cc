// Answers must not depend on the units of variables and rows.

#include <memory>
#include <random>
#include <string>

#include "absl/strings/str_format.h"
#include "gtest/gtest.h"
#include "talweg/core/random_test_util.h"
#include "talweg/linalg/backends.h"
#include "talweg/linalg/kkt.h"
#include "talweg/linalg/kkt_test_util.h"

namespace talweg {
namespace {

struct Tally {
  int tests = 0;
  int status = 0;    // Other status after rescaling.
  int solution = 0;  // Same status, other solution.
  int claimed = 0;   // Of those, reported as accurate.
};

// Factors and solves each system in two units. Leaves out systems too close to
// singular for a fair comparison.
Tally Compare(KktSolver& solver, bool dense, bool exact_rows, int rank,
              TestSystemOptions::Hessian curvature) {
  Tally tally;
  std::mt19937 random = SeededRandom(7);
  for (int i = 0; i < 400; ++i) {
    TestSystemOptions options;
    options.layout = dense        ? TestLayout::kDense
                     : i % 2 == 0 ? TestLayout::kSparse
                                  : TestLayout::kOcp;
    // Without exact rows, an OCP would only be a sparse system.
    if (!exact_rows && !dense) options.layout = TestLayout::kSparse;
    options.num_steps = 4 + i % 30;
    options.num_rows = i % 12;
    options.num_stages = 1 + i % 6;
    options.exact_rows = exact_rows;
    options.curvature = curvature;
    options.spread = i % 3 == 0 ? 4.0 : 1.0;
    options.pinned_share = i % 4 == 0 ? 0.2 : 0.0;
    options.inactive_share = i % 5 == 0 ? 0.3 : 0.0;
    options.rank = rank;
    const auto test = MakeTestSystem(options, random);
    const RescaledSystem other = Rescale(*test, 1 + i % 5, random);
    if (InertiaMargin(test->system) < 1e-8) continue;
    KktSystem without = test->system;
    without.low_rank = nullptr;
    if (InertiaMargin(without) < 1e-8) continue;
    ++tally.tests;

    if (!solver.Analyze(test->system).ok()) ADD_FAILURE();
    const FactorStatus status = solver.Factor(test->system).status;
    Eigen::MatrixXd v(test->rhs.size(), 1), w = v;
    solver.Solve(test->rhs, v);
    if (!solver.Analyze(other.test->system).ok()) ADD_FAILURE();
    const FactorStatus other_status = solver.Factor(other.test->system).status;
    const SolveQuality quality = solver.Solve(other.test->rhs, w);
    if (status != other_status) {
      ++tally.status;
      continue;
    }
    if (status != FactorStatus::kOk) continue;
    w = other.factors.asDiagonal() * w;
    const double error = (v - w).norm() / v.norm();
    if (!(error < 1e-6)) {
      ++tally.solution;
      tally.claimed += quality.accurate;
    }
  }
  return tally;
}

void ExpectSame(KktSolver& solver, bool dense, bool exact_rows, int rank,
                bool indefinite) {
  using Hessian = TestSystemOptions::Hessian;
  const Tally tally =
      Compare(solver, dense, exact_rows, rank,
              indefinite ? Hessian::kIndefinite : Hessian::kPositive);
  const std::string text = absl::StrFormat(
      "%d tests, %d other status, %d other solution (%d called accurate)",
      tally.tests, tally.status, tally.solution, tally.claimed);
  EXPECT_GT(tally.tests, 200) << text;
  EXPECT_EQ(tally.status, 0) << text;
  EXPECT_EQ(tally.solution, 0) << text;
}

TEST(RescalingTest, DenseCholesky) {
  for (bool indefinite : {false, true}) {
    ExpectSame(**MakeCholesky(CholeskyBackend::kDense), true, false, 0,
               indefinite);
  }
}

TEST(RescalingTest, SparseCholesky) {
  for (bool indefinite : {false, true}) {
    ExpectSame(**MakeCholesky(CholeskyBackend::kSparse), false, false, 0,
               indefinite);
  }
}

TEST(RescalingTest, DenseLdl) {
  for (bool indefinite : {false, true}) {
    ExpectSame(**MakeLdl(LdlBackend::kDense), true, true, 0, indefinite);
  }
}

TEST(RescalingTest, Mumps) {
  for (bool indefinite : {false, true}) {
    ExpectSame(**MakeLdl(LdlBackend::kMumps), false, true, 0, indefinite);
  }
}

TEST(RescalingTest, LowRank) {
  ExpectSame(*WithLowRank(*MakeLdl(LdlBackend::kMumps)), false, true, 3, false);
  ExpectSame(*WithLowRank(*MakeCholesky(CholeskyBackend::kSparse)), false,
             false, 3, false);
  ExpectSame(**MakeLdl(LdlBackend::kDense), true, true, 3, false);
}

}  // namespace
}  // namespace talweg
