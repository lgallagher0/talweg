#include "slop/riccati/riccati.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "slop/core/allocation_test_util.h"
#include "slop/linalg/kkt.h"
#include "slop/linalg/kkt_test_util.h"
#include "slop/riccati/random_ocp_test_util.h"

namespace slop {
namespace {

using riccati::RandomOcp;
using riccati::RandomOcpOptions;

const std::vector<RowKind> kAllKinds = {RowKind::kExact, RowKind::kRegularized,
                                        RowKind::kInactive};

const char* Name(FactorStatus status) {
  switch (status) {
    case FactorStatus::kOk:
      return "ok";
    case FactorStatus::kWrongInertia:
      return "wrong inertia";
    case FactorStatus::kSingular:
      return "singular";
    case FactorStatus::kFailed:
      return "failed";
  }
  return "unknown";
}

struct Outcome {
  FactorStatus status;
  Eigen::MatrixXd solution;
  SolveQuality quality;
};

Outcome FactorAndSolve(KktSolver& solver, const KktSystem& system,
                       const Eigen::MatrixXd& rhs) {
  Outcome outcome;
  EXPECT_TRUE(solver.Analyze(system).ok());
  outcome.status = solver.Factor(system).status;
  outcome.solution.resize(rhs.rows(), rhs.cols());
  if (outcome.status != FactorStatus::kFailed) {
    outcome.quality = solver.Solve(rhs, outcome.solution);
  }
  return outcome;
}

struct Tally {
  int ok = 0;
  int wrong_inertia = 0;
  int singular = 0;
};

// Statuses must agree, and so must complete solutions when they are kOk.
//
// A system that is both indefinite and has dependent rows is judged by counting
// eigenvalues in the reference, and by what is wrong with the Hessian here, so
// both answers are fine.
Tally CompareWithReference(const RandomOcpOptions& options, int count,
                           int num_rhs = 1, double tolerance = 1e-7) {
  Tally tally;
  for (int seed = 0; seed < count; ++seed) {
    SCOPED_TRACE("seed " + std::to_string(seed));
    RandomOcp ocp(options, seed);
    const Eigen::MatrixXd rhs = ocp.RandomMatrix(
        ocp.system.num_steps() + ocp.system.num_rows(), num_rhs);
    auto reference = MakeReferenceKktSolver();
    auto riccati = MakeRiccati();
    const Outcome expected = FactorAndSolve(*reference, ocp.system, rhs);
    const Outcome actual = FactorAndSolve(*riccati, ocp.system, rhs);
    if (expected.status != actual.status) {
      const bool both_bad = expected.status == FactorStatus::kSingular &&
                            actual.status == FactorStatus::kWrongInertia;
      EXPECT_TRUE(both_bad)
          << Name(expected.status) << " but got " << Name(actual.status);
    }
    if (actual.status == FactorStatus::kWrongInertia) ++tally.wrong_inertia;
    if (actual.status == FactorStatus::kSingular) ++tally.singular;
    if (actual.status != FactorStatus::kOk ||
        expected.status != FactorStatus::kOk) {
      continue;
    }
    ++tally.ok;
    EXPECT_TRUE(actual.quality.accurate) << actual.quality.error;
    // More would mean that refinement hides an error in the recursion.
    EXPECT_LE(actual.quality.refinements, 2);
    for (Index c = 0; c < num_rhs; ++c) {
      const double scale =
          1.0 + expected.solution.col(c).lpNorm<Eigen::Infinity>();
      const double error = (expected.solution.col(c) - actual.solution.col(c))
                               .lpNorm<Eigen::Infinity>();
      if (error < tolerance * scale) continue;
      // Roundoff in the data alone moves the solution of a nearly singular
      // system by about its size over the margin.
      const double roundoff = 1e-15 / InertiaMargin(ocp.system);
      EXPECT_LT(error, std::max(tolerance, roundoff) * scale) << roundoff;
    }
    if (::testing::Test::HasFailure()) break;
  }
  return tally;
}

TEST(RiccatiTest, PlainLinearQuadratic) {
  EXPECT_EQ(CompareWithReference({}, 200).ok, 200);
}

TEST(RiccatiTest, SingleStage) {
  RandomOcpOptions options;
  options.num_stages = 1;
  options.max_constraints = 2;
  options.row_kinds = kAllKinds;
  options.fixed_initial = 0.5;
  options.max_parameters = 2;
  EXPECT_GT(CompareWithReference(options, 300).ok, 100);
}

TEST(RiccatiTest, RegularizedAndInactiveRows) {
  RandomOcpOptions options;
  options.max_constraints = 4;
  options.row_kinds = {RowKind::kRegularized, RowKind::kInactive};
  EXPECT_EQ(CompareWithReference(options, 200).ok, 200);
}

TEST(RiccatiTest, RowsWithVeryDifferentD) {
  RandomOcpOptions options;
  options.max_constraints = 4;
  options.row_kinds = {RowKind::kRegularized};
  options.d_spread = 5.0;
  EXPECT_EQ(CompareWithReference(options, 200).ok, 200);
}

TEST(RiccatiTest, ExactRows) {
  RandomOcpOptions options;
  options.max_constraints = 2;
  options.max_controls = 4;
  options.row_kinds = {RowKind::kExact};
  const Tally tally = CompareWithReference(options, 500);
  EXPECT_GT(tally.ok, 100);
  EXPECT_GT(tally.singular, 50);
}

TEST(RiccatiTest, StateOnlyExactRows) {
  RandomOcpOptions options;
  options.max_constraints = 1;
  options.max_controls = 4;
  options.row_kinds = {RowKind::kExact, RowKind::kInactive};
  options.state_only = 0.8;
  const Tally tally = CompareWithReference(options, 500);
  EXPECT_GT(tally.ok, 100);
  EXPECT_GT(tally.singular, 50);
}

// Large stages that are mostly zeros have products of their own.
TEST(RiccatiTest, SparseStages) {
  RandomOcpOptions options;
  options.uniform = true;
  options.max_states = 14;
  options.max_controls = 9;
  options.max_constraints = 9;
  options.row_kinds = kAllKinds;
  options.fixed_initial = 0.2;
  for (const double zeros : {0.6, 0.93}) {
    options.zeros = zeros;
    EXPECT_GT(CompareWithReference(options, 60).ok, 10);
  }
}

TEST(RiccatiTest, RegularizedDynamics) {
  RandomOcpOptions options;
  options.regularized_dynamics = 1.0;
  EXPECT_EQ(CompareWithReference(options, 200).ok, 200);
  options.regularized_dynamics = 0.5;
  options.max_constraints = 2;
  options.row_kinds = {RowKind::kExact, RowKind::kRegularized};
  options.state_only = 0.5;
  EXPECT_GT(CompareWithReference(options, 500).ok, 100);
}

TEST(RiccatiTest, OtherNextStateBlocks) {
  RandomOcpOptions options;
  options.max_constraints = 1;
  options.row_kinds = kAllKinds;
  options.state_only = 0.5;
  options.regularized_dynamics = 0.2;
  options.max_parameters = 1;
  options.next_state = RandomOcpOptions::NextState::kDiagonal;
  EXPECT_GT(CompareWithReference(options, 300).ok, 100);
  options.next_state = RandomOcpOptions::NextState::kGeneral;
  EXPECT_GT(CompareWithReference(options, 300).ok, 100);
}

TEST(RiccatiTest, PinnedVariables) {
  RandomOcpOptions options;
  options.pinned = 0.1;
  options.max_controls = 4;
  options.max_constraints = 1;
  options.row_kinds = kAllKinds;
  options.max_parameters = 1;
  options.fixed_initial = 0.5;
  EXPECT_GT(CompareWithReference(options, 500).ok, 100);
}

TEST(RiccatiTest, FreeAndPartlyFreeFirstState) {
  RandomOcpOptions options;
  options.fixed_initial = 0.0;
  EXPECT_EQ(CompareWithReference(options, 200).ok, 200);
  options.fixed_initial = 0.5;
  options.max_constraints = 1;
  options.row_kinds = {RowKind::kExact};
  options.state_only = 0.5;
  EXPECT_GT(CompareWithReference(options, 500).ok, 200);
}

TEST(RiccatiTest, Parameters) {
  RandomOcpOptions options;
  options.max_parameters = 3;
  EXPECT_EQ(CompareWithReference(options, 200).ok, 200);
  options.max_constraints = 2;
  options.row_kinds = kAllKinds;
  options.state_only = 0.3;
  EXPECT_GT(CompareWithReference(options, 500).ok, 100);
}

TEST(RiccatiTest, NoHessian) {
  RandomOcpOptions options;
  options.with_hessian = false;
  options.max_constraints = 2;
  options.row_kinds = {RowKind::kRegularized};
  EXPECT_GT(CompareWithReference(options, 100).ok, 90);
}

// Sizes with and without code of their own, and large ones.
TEST(RiccatiTest, PlainStagesOfEverySize) {
  for (int nx = 1; nx <= 26; ++nx) {
    for (int nu : {0, 1, 2, 3, 4, 6, 12}) {
      SCOPED_TRACE(testing::Message() << nx << ", " << nu);
      RandomOcpOptions options;
      options.uniform = true;
      options.num_stages = 4;
      options.max_states = nx;
      options.max_controls = nu;
      options.max_constraints = 3;
      options.row_kinds = {RowKind::kRegularized, RowKind::kInactive};
      RandomOcp ocp(options, 1);
      const Eigen::MatrixXd rhs =
          ocp.RandomMatrix(ocp.system.num_steps() + ocp.system.num_rows(), 1);
      auto solver = MakeRiccati();
      solver->set_refinement({.max_refinements = 0, .tolerance = 1e-11});
      const Outcome outcome = FactorAndSolve(*solver, ocp.system, rhs);
      EXPECT_EQ(outcome.status, FactorStatus::kOk);
      EXPECT_TRUE(outcome.quality.accurate) << outcome.quality.error;
    }
  }
}

TEST(RiccatiTest, IndefinitePlainStages) {
  RandomOcpOptions options;
  options.min_curvature = -0.35;
  options.max_constraints = 1;
  options.num_stages = 3;
  const Tally tally = CompareWithReference(options, 1000);
  EXPECT_GT(tally.ok, 100);
  EXPECT_GT(tally.wrong_inertia, 200);
}

TEST(RiccatiTest, IndefiniteHessians) {
  RandomOcpOptions options;
  options.min_curvature = -0.35;
  options.max_constraints = 1;
  options.row_kinds = kAllKinds;
  options.regularized_dynamics = 0.2;
  options.max_parameters = 1;
  options.fixed_initial = 0.7;
  options.num_stages = 3;
  const Tally tally = CompareWithReference(options, 1000);
  EXPECT_GT(tally.ok, 100);
  EXPECT_GT(tally.wrong_inertia, 200);
}

TEST(RiccatiTest, EverythingTogether) {
  RandomOcpOptions options;
  options.max_states = 5;
  options.max_controls = 5;
  options.max_constraints = 3;
  options.row_kinds = kAllKinds;
  options.state_only = 0.3;
  options.regularized_dynamics = 0.2;
  options.max_parameters = 2;
  options.pinned = 0.05;
  options.fixed_initial = 0.6;
  options.next_state = RandomOcpOptions::NextState::kGeneral;
  options.min_curvature = -0.15;
  const Tally tally = CompareWithReference(options, 2000, /*num_rhs=*/2);
  EXPECT_GT(tally.ok, 500);
  EXPECT_GT(tally.wrong_inertia, 50);
  EXPECT_GT(tally.singular, 50);
}

// The recursion alone, without refinement to hide mistakes.
TEST(RiccatiTest, AccurateWithoutRefinement) {
  RandomOcpOptions options;
  options.max_constraints = 2;
  options.max_controls = 5;
  options.row_kinds = kAllKinds;
  options.state_only = 0.2;
  options.regularized_dynamics = 0.3;
  options.max_parameters = 2;
  options.fixed_initial = 0.5;
  options.next_state = RandomOcpOptions::NextState::kGeneral;
  int ok = 0;
  std::vector<double> errors;
  for (int seed = 0; seed < 500; ++seed) {
    RandomOcp ocp(options, seed);
    auto solver = MakeRiccati();
    solver->set_refinement({.max_refinements = 0, .tolerance = 1e-10});
    const Eigen::MatrixXd rhs =
        ocp.RandomMatrix(ocp.system.num_steps() + ocp.system.num_rows(), 1);
    const Outcome outcome = FactorAndSolve(*solver, ocp.system, rhs);
    if (outcome.status != FactorStatus::kOk) continue;
    ++ok;
    errors.push_back(outcome.quality.error);
  }
  std::sort(errors.begin(), errors.end());
  ASSERT_GT(ok, 200);
  EXPECT_LT(errors[ok / 2], 1e-14);
  EXPECT_LT(errors[ok * 99 / 100], 1e-11);
}

// Repeats a row that decides a control, in another multiple, and a row on the
// state that the stage before has to meet.
void AddDependentRows(RandomOcp& ocp, double perturbation) {
  const StageOffsets& s = ocp.offsets->stages[2];
  auto j = ocp.jacobian.stage(2);
  const Index first = s.num_dynamics;
  j.row(first + 1) = -3.0 * j.row(first);
  j.row(first + 1) += perturbation * ocp.RandomMatrix(1, j.cols());
}

RandomOcpOptions DependentOptions() {
  RandomOcpOptions options;
  options.uniform = true;
  options.max_controls = 3;
  options.max_constraints = 2;
  options.row_kinds = {RowKind::kExact};
  return options;
}

TEST(RiccatiTest, DependentRowsWithDualRegularization) {
  for (double state_only : {0.0, 1.0}) {
    RandomOcpOptions options = DependentOptions();
    options.state_only = state_only;
    options.max_states = state_only > 0.0 ? 6 : 4;
    options.max_controls = 4;
    for (int seed = 0; seed < 100; ++seed) {
      SCOPED_TRACE(seed);
      RandomOcp ocp(options, seed);
      // Few enough rows in the other stages to be feasible.
      for (int k : {0, 1, 3, 4}) {
        const StageOffsets& s = ocp.offsets->stages[k];
        for (Index i = 0; i < s.num_constraints; ++i) {
          ocp.system.kinds[s.constraints + i] = RowKind::kInactive;
        }
      }
      AddDependentRows(ocp, 0.0);
      const Index n = ocp.system.num_steps();
      const Index size = n + ocp.system.num_rows();
      const Eigen::VectorXd known = ocp.RandomMatrix(size, 1);
      Eigen::VectorXd rhs(size);
      ocp.system.Residual(Eigen::VectorXd::Zero(size), known, rhs);
      rhs = -rhs;

      auto solver = MakeRiccati();
      auto reference = MakeReferenceKktSolver();
      EXPECT_EQ(FactorAndSolve(*solver, ocp.system, rhs).status,
                FactorStatus::kSingular);
      ocp.system.dual_regularization = 1e-8;
      const Outcome expected = FactorAndSolve(*reference, ocp.system, rhs);
      Outcome actual = FactorAndSolve(*solver, ocp.system, rhs);
      EXPECT_EQ(expected.status, FactorStatus::kOk);
      EXPECT_EQ(actual.status, FactorStatus::kOk);
      EXPECT_TRUE(actual.quality.accurate) << actual.quality.error;
      // Multipliers are not unique, but J' y is.
      EXPECT_LT((actual.solution.topRows(n) - known.head(n)).norm(), 1e-8);
      Eigen::VectorXd a = Eigen::VectorXd::Zero(n);
      Eigen::VectorXd b = Eigen::VectorXd::Zero(n);
      ocp.jacobian.TransposeMultiplyAdd(
          1.0, actual.solution.col(0).tail(ocp.system.num_rows()), a);
      ocp.jacobian.TransposeMultiplyAdd(1.0, known.tail(ocp.system.num_rows()),
                                        b);
      EXPECT_LT((a - b).norm(), 1e-7);

      // Now the two rows contradict each other.
      rhs[n + ocp.offsets->stages[2].constraints] += 1.0;
      actual = FactorAndSolve(*solver, ocp.system, rhs);
      EXPECT_FALSE(actual.quality.accurate);
      EXPECT_GT(actual.quality.error, 1e-4);
      EXPECT_TRUE(actual.solution.allFinite());
    }
  }
}

TEST(RiccatiTest, NearlyDependentRows) {
  for (int seed = 0; seed < 50; ++seed) {
    SCOPED_TRACE(seed);
    for (double perturbation : {1e-3, 1e-5, 1e-6, 1e-10, 1e-12}) {
      SCOPED_TRACE(perturbation);
      RandomOcp ocp(DependentOptions(), seed);
      for (int k : {0, 1, 3, 4}) {
        const StageOffsets& s = ocp.offsets->stages[k];
        for (Index i = 0; i < s.num_constraints; ++i) {
          ocp.system.kinds[s.constraints + i] = RowKind::kInactive;
        }
      }
      // A large row must not change what counts as small.
      AddDependentRows(ocp, perturbation);
      auto j = ocp.jacobian.stage(2);
      j.row(ocp.offsets->stages[2].num_dynamics + 1) *= 1e3;
      const Eigen::MatrixXd rhs =
          ocp.RandomMatrix(ocp.system.num_steps() + ocp.system.num_rows(), 1);
      auto solver = MakeRiccati();
      const Outcome outcome = FactorAndSolve(*solver, ocp.system, rhs);
      if (perturbation < 1e-9) {
        EXPECT_EQ(outcome.status, FactorStatus::kSingular);
      } else {
        EXPECT_EQ(outcome.status, FactorStatus::kOk);
        EXPECT_TRUE(outcome.quality.accurate) << outcome.quality.error;
      }
    }
  }
}

// Barrier terms from almost inactive to almost at a bound.
TEST(RiccatiTest, BadlyScaledBarrierTerms) {
  RandomOcpOptions options;
  options.max_constraints = 4;
  options.max_controls = 4;
  options.row_kinds = {RowKind::kRegularized};
  options.d_spread = 10.0;
  for (int seed = 0; seed < 300; ++seed) {
    SCOPED_TRACE(seed);
    RandomOcp ocp(options, seed);
    for (Index j = 0; j < ocp.system.num_steps(); ++j) {
      if (ocp.Chance(0.3)) {
        ocp.system.diagonal[j] = std::pow(10.0, ocp.Uniform(-8.0, 10.0));
      }
    }
    const Eigen::MatrixXd rhs =
        ocp.RandomMatrix(ocp.system.num_steps() + ocp.system.num_rows(), 1);
    auto solver = MakeRiccati();
    const Outcome outcome = FactorAndSolve(*solver, ocp.system, rhs);
    EXPECT_EQ(outcome.status, FactorStatus::kOk);
    EXPECT_TRUE(outcome.quality.accurate) << outcome.quality.error;
  }
}

TEST(RiccatiTest, LongHorizons) {
  for (bool constrained : {false, true}) {
    for (double regularized_dynamics : {0.0, 1.0}) {
      RandomOcpOptions options;
      options.num_stages = 1001;
      options.uniform = true;
      options.max_states = 6;
      options.max_controls = 3;
      options.max_parameters = 1;
      options.regularized_dynamics = regularized_dynamics;
      if (constrained) {
        options.max_constraints = 1;
        options.row_kinds = kAllKinds;
      }
      RandomOcp ocp(options, 5);
      // No controls are left at the end.
      const StageOffsets& last = ocp.offsets->stages.back();
      for (Index i = 0; i < last.num_constraints; ++i) {
        ocp.system.kinds[last.constraints + i] = RowKind::kInactive;
      }
      const Eigen::MatrixXd rhs =
          ocp.RandomMatrix(ocp.system.num_steps() + ocp.system.num_rows(), 1);
      auto solver = MakeRiccati();
      const Outcome outcome = FactorAndSolve(*solver, ocp.system, rhs);
      EXPECT_EQ(outcome.status, FactorStatus::kOk);
      EXPECT_TRUE(outcome.quality.accurate) << outcome.quality.error;
      EXPECT_LE(outcome.quality.refinements, 1);
    }
  }
}

// du = k + K dx + K_p dp, checked by changing the right-hand side of the first
// state and of a parameter, which leaves k alone.
TEST(RiccatiTest, FeedbackGains) {
  RandomOcpOptions options;
  options.max_controls = 4;
  options.max_constraints = 1;
  options.row_kinds = kAllKinds;
  options.regularized_dynamics = 0.1;
  options.max_parameters = 1;  // None in half of the problems.
  int ok = 0;
  for (int seed = 0; seed < 200; ++seed) {
    SCOPED_TRACE(seed);
    RandomOcp ocp(options, seed);
    Eigen::MatrixXd rhs =
        ocp.RandomMatrix(ocp.system.num_steps() + ocp.system.num_rows(), 2);
    rhs.col(1) = rhs.col(0);
    rhs.col(1).segment(ocp.system.num_steps(), ocp.offsets->num_initial_rows) +=
        ocp.RandomMatrix(ocp.offsets->num_initial_rows, 1);
    rhs.col(1).segment(ocp.offsets->parameters, ocp.offsets->num_parameters) +=
        ocp.RandomMatrix(ocp.offsets->num_parameters, 1);
    auto solver = MakeRiccati();
    const Outcome outcome = FactorAndSolve(*solver, ocp.system, rhs);
    if (outcome.status != FactorStatus::kOk) continue;
    ++ok;
    const FeedbackGains* gains = solver->gains();
    ASSERT_NE(gains, nullptr);
    const Eigen::VectorXd change =
        outcome.solution.col(1) - outcome.solution.col(0);
    const Eigen::VectorXd dp =
        change.segment(ocp.offsets->parameters, ocp.offsets->num_parameters);
    for (size_t k = 0; k < ocp.offsets->stages.size(); ++k) {
      const StageOffsets& s = ocp.offsets->stages[k];
      const Eigen::VectorXd expected =
          gains->state[k] * change.segment(s.x, s.nx) +
          gains->parameters[k] * dp;
      EXPECT_LT((change.segment(s.u, s.nu) - expected).norm(),
                1e-8 * (1.0 + change.norm()));
    }
  }
  EXPECT_GT(ok, 100);
}

// The state that a controller measures need not be where a pinned one should
// be. So its column of the gains is that of the row dx = 0, not zero.
TEST(RiccatiTest, FeedbackGainsOfPinnedStates) {
  RandomOcpOptions options;
  options.uniform = true;
  options.max_constraints = 1;
  options.max_parameters = 1;
  options.fixed_initial = 0.5;
  for (int seed = 0; seed < 50; ++seed) {
    SCOPED_TRACE(seed);
    RandomOcp ocp(options, seed);
    const int pinned = 1 + seed % 3;  // The stage.
    const StageOffsets& s = ocp.offsets->stages[pinned];
    ocp.system.kinds[s.constraints] = RowKind::kExact;
    ocp.system.d[s.constraints] = 0.0;
    ocp.jacobian.stage(pinned).row(s.num_dynamics).setZero();
    ocp.jacobian.stage(pinned)(s.num_dynamics, 1) = 1.0;
    auto by_row = MakeRiccati();
    ASSERT_TRUE(by_row->Analyze(ocp.system).ok());
    ASSERT_EQ(by_row->Factor(ocp.system).status, FactorStatus::kOk);
    const FeedbackGains expected = *by_row->gains();

    ocp.system.kinds[s.constraints] = RowKind::kInactive;
    ocp.system.pinned.assign(ocp.system.num_steps(), 0);
    ocp.system.pinned[s.x + 1] = 1;
    auto by_pin = MakeRiccati();
    ASSERT_TRUE(by_pin->Analyze(ocp.system).ok());
    ASSERT_EQ(by_pin->Factor(ocp.system).status, FactorStatus::kOk);
    const FeedbackGains& actual = *by_pin->gains();
    for (size_t k = 0; k < expected.state.size(); ++k) {
      EXPECT_LT((actual.state[k] - expected.state[k]).norm(), 1e-9);
      EXPECT_LT((actual.parameters[k] - expected.parameters[k]).norm(), 1e-9);
    }
    EXPECT_GT(actual.state[pinned].col(1).norm(), 1e-3);
  }
}

// x+ = x + u with costs (x^2 + u^2) / 2 and x = 0 at stage 1. From any other
// state there, u = -x / 2 is best.
TEST(RiccatiTest, GainReactsToAPinnedState) {
  OcpLayout layout;
  layout.num_initial_rows = 1;
  for (const int nu : {1, 1, 0}) {
    layout.stages.push_back({.num_states = 1, .num_controls = nu});
  }
  const auto offsets = std::make_shared<const OcpOffsets>(layout);
  StoredMatrix hessian = StoredMatrix::OcpHessian(offsets);
  StoredMatrix jacobian = StoredMatrix::OcpJacobian(offsets);
  jacobian.initial().setIdentity();
  for (int k = 0; k < 3; ++k) hessian.stage(k).setIdentity();
  for (int k = 0; k < 2; ++k) {
    jacobian.stage(k).setOnes();
    jacobian.next_state(k)(0, 0) = -1.0;
  }
  KktSystem system;
  system.hessian = &hessian;
  system.jacobian = &jacobian;
  system.Reset();
  system.pinned.assign(system.num_steps(), 0);
  system.pinned[offsets->stages[1].x] = 1;
  auto solver = MakeRiccati();
  ASSERT_TRUE(solver->Analyze(system).ok());
  ASSERT_EQ(solver->Factor(system).status, FactorStatus::kOk);
  EXPECT_NEAR(solver->gains()->state[0](0, 0), -1.0, 1e-14);
  EXPECT_NEAR(solver->gains()->state[1](0, 0), -0.5, 1e-14);
}

// min |u|^2 / 2 with x + u = 2 and x - u = 0 on a stage whose successor has no
// states. One of the rows is left for the state.
TEST(RiccatiTest, RowsBeforeAStageWithoutStates) {
  OcpLayout layout;
  layout.stages.push_back(
      {.num_states = 1, .num_controls = 1, .num_constraints = 2});
  layout.stages.push_back({.num_states = 0, .num_controls = 0});
  layout.stages.push_back({.num_states = 1, .num_controls = 0});
  const auto offsets = std::make_shared<const OcpOffsets>(layout);
  StoredMatrix hessian = StoredMatrix::OcpHessian(offsets);
  StoredMatrix jacobian = StoredMatrix::OcpJacobian(offsets);
  hessian.stage(0)(1, 1) = 1.0;
  hessian.stage(2).setIdentity();
  jacobian.stage(0) << 1.0, 1.0, 1.0, -1.0;
  jacobian.next_state(1)(0, 0) = -1.0;
  KktSystem system;
  system.hessian = &hessian;
  system.jacobian = &jacobian;
  system.Reset();
  auto solver = MakeRiccati();
  ASSERT_TRUE(solver->Analyze(system).ok());
  ASSERT_EQ(solver->Factor(system).status, FactorStatus::kOk);
  Eigen::VectorXd rhs = Eigen::VectorXd::Zero(6);
  rhs[system.num_steps() + offsets->stages[0].constraints] = 2.0;
  Eigen::MatrixXd solution(6, 1);
  EXPECT_TRUE(solver->Solve(rhs, solution).accurate);
  EXPECT_NEAR(solution(offsets->stages[0].x), 1.0, 1e-12);
  EXPECT_NEAR(solution(offsets->stages[0].u), 1.0, 1e-12);
}

// One solver, many factorizations with other kinds and values, no allocation.
TEST(RiccatiTest, ReusesItsMemory) {
  RandomOcpOptions options;
  options.max_controls = 4;
  options.max_constraints = 2;
  options.max_parameters = 2;
  options.row_kinds = kAllKinds;
  options.fixed_initial = 0.5;
  options.next_state = RandomOcpOptions::NextState::kGeneral;
  RandomOcp ocp(options, 3);
  auto solver = MakeRiccati();
  ASSERT_TRUE(solver->Analyze(ocp.system).ok());
  const Index size = ocp.system.num_steps() + ocp.system.num_rows();
  Eigen::MatrixXd solution(size, 2);
  int ok = 0;
  for (int pass = 0; pass < 300; ++pass) {
    SCOPED_TRACE(pass);
    for (Index i = 0; i < ocp.system.num_rows(); ++i) {
      const bool dynamics = [&] {
        for (const StageOffsets& s : ocp.offsets->stages) {
          if (i >= s.dynamics && i < s.dynamics + s.num_dynamics) return true;
        }
        return false;
      }();
      RowKind kind = kAllKinds[ocp.Integer(0, kAllKinds.size() - 1)];
      if (i < ocp.offsets->num_initial_rows) kind = RowKind::kExact;
      if (dynamics && kind != RowKind::kExact) kind = RowKind::kRegularized;
      ocp.system.kinds[i] = kind;
      ocp.system.d[i] = kind == RowKind::kExact ? 0.0 : ocp.Uniform(0.1, 2.0);
    }
    ocp.system.pinned.assign(ocp.system.num_steps(), 0);
    for (unsigned char& pinned : ocp.system.pinned) pinned = ocp.Chance(0.05);
    const Eigen::MatrixXd rhs = ocp.RandomMatrix(size, 2);
    if (pass == 0) {  // The base class sizes its vectors here.
      solver->Factor(ocp.system);
      solver->Solve(rhs, solution);
    }
    AllowEigenAllocation(false);
    const FactorStatus status = solver->Factor(ocp.system).status;
    const SolveQuality quality = solver->Solve(rhs, solution);
    const FeedbackGains* gains = solver->gains();
    AllowEigenAllocation(true);
    if (status == FactorStatus::kOk) {
      EXPECT_NE(gains, nullptr);
      ++ok;
      EXPECT_TRUE(quality.accurate);
    }
  }
  EXPECT_GT(ok, 50);
}

// The infeasibility test pins the initial state. Later systems do not.
TEST(RiccatiTest, ForgetsPinnedVariables) {
  RandomOcp ocp(RandomOcpOptions(), 5);
  auto solver = MakeRiccati();
  ASSERT_TRUE(solver->Analyze(ocp.system).ok());
  const Index size = ocp.system.num_steps() + ocp.system.num_rows();
  const Eigen::MatrixXd rhs = ocp.RandomMatrix(size, 1);
  Eigen::MatrixXd solution(size, 1);
  ocp.system.pinned.assign(ocp.system.num_steps(), 0);
  const StageOffsets& first = ocp.offsets->stages[0];
  for (Index j = 0; j < first.nx + first.nu; ++j) {
    ocp.system.pinned[first.x + j] = 1;
  }
  solver->Factor(ocp.system);
  ocp.system.pinned.clear();
  ASSERT_EQ(solver->Factor(ocp.system).status, FactorStatus::kOk);
  EXPECT_TRUE(solver->Solve(rhs, solution).accurate);
}

TEST(RiccatiTest, SolvesAgainWithoutFactoring) {
  RandomOcp ocp({}, 1);
  auto solver = MakeRiccati();
  const Index size = ocp.system.num_steps() + ocp.system.num_rows();
  const Eigen::MatrixXd rhs = ocp.RandomMatrix(size, 3);
  const Outcome all = FactorAndSolve(*solver, ocp.system, rhs);
  Eigen::MatrixXd one(size, 1);
  for (int c = 2; c >= 0; --c) {
    solver->Solve(rhs.col(c), one);
    EXPECT_LT((one - all.solution.col(c)).norm(), 1e-10);
  }
  EXPECT_EQ(solver->num_factorizations(), 1);
}

TEST(RiccatiTest, BadValuesFail) {
  RandomOcpOptions options;
  options.uniform = true;
  options.max_constraints = 1;
  options.row_kinds = {RowKind::kExact};
  const double nan = std::nan("");
  for (int k : {0, 2, 4}) {
    for (int which = 0; which < 4; ++which) {
      SCOPED_TRACE(testing::Message() << "stage " << k << ", case " << which);
      RandomOcp ocp(options, 1);
      const StageOffsets& s = ocp.offsets->stages[k];
      if (which == 0) ocp.hessian.stage(k)(1, 0) = nan;
      if (which == 1) ocp.system.diagonal[s.x + 1] = kInfinity;
      if (which == 2) ocp.jacobian.stage(k)(s.num_dynamics, 1) = nan;
      if (which == 3) {
        if (s.num_dynamics == 0) continue;
        ocp.jacobian.stage(k)(1, 1) = nan;
      }
      auto solver = MakeRiccati();
      ASSERT_TRUE(solver->Analyze(ocp.system).ok());
      EXPECT_EQ(solver->Factor(ocp.system).status, FactorStatus::kFailed);
    }
  }
}

TEST(RiccatiTest, RejectsOtherLayouts) {
  const StoredMatrix dense = StoredMatrix::Dense(2, 3);
  KktSystem system;
  system.jacobian = &dense;
  system.Reset();
  EXPECT_FALSE(MakeRiccati()->Analyze(system).ok());
}

}  // namespace
}  // namespace slop
