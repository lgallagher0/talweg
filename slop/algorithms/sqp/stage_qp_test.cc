// InteriorQp with Riccati, as FilterSqp uses it for problems with stages.

#include <cmath>

#include "gtest/gtest.h"
#include "slop/core/allocation_test_util.h"
#include "slop/qp/backends.h"
#include "slop/qp/shifted_qp.h"
#include "slop/riccati/random_ocp_test_util.h"
#include "slop/riccati/riccati.h"

namespace slop {
namespace {

// Feasible. Dynamics are equalities. Other rows are equalities or have one or
// two bounds, and many are active.
struct StageQp {
  riccati::RandomOcp ocp;
  QpProblem qp;

  explicit StageQp(int seed)
      : ocp({.num_stages = 8,
             .max_constraints = 3,
             .max_parameters = seed % 3,
             .fixed_initial = seed % 5 == 0 ? 0.5 : -1.0},
            seed) {
    const Index n = ocp.jacobian.cols();
    qp.hessian = &ocp.hessian;
    qp.a = &ocp.jacobian;
    qp.diagonal = Eigen::VectorXd::Constant(n, 1e-3);
    qp.gradient = ocp.RandomMatrix(n, 1);
    const Eigen::VectorXd inside = ocp.RandomMatrix(n, 1);
    qp.lower = inside.array() - 1.0;
    qp.upper = inside.array() + 1.0;
    qp.row_upper.setZero(ocp.jacobian.rows());
    ocp.jacobian.MultiplyAdd(1.0, inside, qp.row_upper);
    qp.row_lower = qp.row_upper;
    for (Index i = 0; i < qp.row_lower.size(); ++i) {
      if (ocp.system.kinds[i] == RowKind::kExact) continue;  // Dynamics.
      if (ocp.Chance(0.7)) qp.row_lower[i] -= 0.5;
      if (ocp.Chance(0.3)) qp.row_lower[i] = -kInfinity;
    }
  }
  // As in restoration: every row may be violated, dynamics too.
  void MakeSoft() { qp.row_weight.setConstant(qp.a->rows(), 0.5); }
};

QpStatus Solve(QpBackend& solver, const QpProblem& qp, QpResult* result) {
  EXPECT_TRUE(solver.Setup(qp).ok());
  solver.Solve(qp, 1e-9, nullptr, result);
  return result->status;
}

TEST(StageQpTest, AgreesWithPiqp) {
  for (int k = 0; k < 100; ++k) {
    StageQp problem(k);
    if (k % 4 == 3) problem.MakeSoft();
    const QpProblem& qp = problem.qp;
    std::unique_ptr<KktSolver> kkt = MakeRiccati();
    KktSystem system;
    system.hessian = qp.hessian;
    system.jacobian = qp.a;
    system.Reset();
    ASSERT_TRUE(kkt->Analyze(system).ok());
    ShiftedQp solver(MakeInteriorQp(MakeRiccati()), Shift{},
                     /*convex_matrix=*/false);
    solver.set_kkt_solver(kkt.get());
    QpResult result, expected;
    ASSERT_EQ(Solve(*MakePiqp(), qp, &expected), QpStatus::kSolved) << k;
    ASSERT_EQ(Solve(solver, qp, &result), QpStatus::kSolved) << k;
    EXPECT_EQ(solver.shift(), 0.0) << k;
    EXPECT_LT((result.d - expected.d).lpNorm<Eigen::Infinity>(), 1e-5) << k;
  }
}

// The unit of a constraint must not matter.
TEST(StageQpTest, BadlyScaledRows) {
  for (int k = 0; k < 200; ++k) {
    StageQp problem(k);
    QpProblem& qp = problem.qp;
    QpResult expected, result;
    ASSERT_EQ(Solve(*MakeInteriorQp(MakeRiccati()), qp, &expected),
              QpStatus::kSolved)
        << k;
    StoredMatrix& jacobian = problem.ocp.jacobian;
    for (size_t t = 0; t < jacobian.ocp().stages.size(); ++t) {
      const StageOffsets& stage = jacobian.ocp().stages[t];
      for (Index i = 0; i < stage.num_constraints; ++i) {
        const double unit =
            std::pow(10.0, 5.0 * problem.ocp.RandomMatrix(1, 1)(0));
        jacobian.stage(t).row(stage.num_dynamics + i) *= unit;
        qp.row_lower[stage.constraints + i] *= unit;
        qp.row_upper[stage.constraints + i] *= unit;
      }
    }
    EXPECT_EQ(Solve(*MakeInteriorQp(MakeRiccati()), qp, &result),
              QpStatus::kSolved)
        << k;
    EXPECT_LT((result.d - expected.d).lpNorm<Eigen::Infinity>(), 1e-5) << k;
  }
}

// The last state would have to leave its bounds.
TEST(StageQpTest, ProvesInfeasibility) {
  for (int k = 0; k < 200; ++k) {
    StageQp problem(k);
    QpProblem& qp = problem.qp;
    for (Index i = 0; i < qp.row_lower.size(); ++i) {
      if (problem.ocp.system.kinds[i] != RowKind::kExact) continue;
      qp.row_lower[i] += 100.0;
      qp.row_upper[i] += 100.0;
    }
    QpResult result;
    EXPECT_EQ(Solve(*MakeInteriorQp(MakeRiccati()), qp, &result),
              QpStatus::kInfeasible)
        << k;
    problem.MakeSoft();
    EXPECT_EQ(Solve(*MakeInteriorQp(MakeRiccati()), qp, &result),
              QpStatus::kSolved)
        << k;
  }
}

TEST(StageQpTest, DoesNotAllocateAfterTheFirstSolve) {
  for (const bool soft : {false, true}) {
    StageQp problem(1);
    if (soft) problem.MakeSoft();
    const std::unique_ptr<QpBackend> solver = MakeInteriorQp(MakeRiccati());
    QpResult result;
    ASSERT_EQ(Solve(*solver, problem.qp, &result), QpStatus::kSolved);
    problem.qp.gradient *= -1.0;
    AllowEigenAllocation(false);
    solver->Solve(problem.qp, 1e-9, nullptr, &result);
    AllowEigenAllocation(true);
    EXPECT_EQ(result.status, QpStatus::kSolved);
  }
}

}  // namespace
}  // namespace slop
