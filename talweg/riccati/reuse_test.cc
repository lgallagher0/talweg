// One solver goes through many systems of the same pattern. Each verdict must
// be the dense reference's, and each solution must solve the system.

#include <algorithm>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "talweg/core/random_test_util.h"
#include "talweg/riccati/random_ocp_test_util.h"
#include "talweg/riccati/riccati.h"

namespace talweg {
namespace {

using riccati::RandomOcp;
using riccati::RandomOcpOptions;

TEST(RiccatiReuseTest, AgreesWithTheDenseReference) {
  int ok = 0, singular = 0, wrong_inertia = 0;
  for (int seed = 0; seed < 150; ++seed) {
    RandomOcpOptions options;
    options.num_stages = 1 + seed % 8;
    options.max_controls = 4;
    options.max_constraints = 2;
    options.max_parameters = seed % 3;
    options.fixed_initial = seed % 2 == 0 ? -1.0 : 0.5;
    options.next_state = static_cast<RandomOcpOptions::NextState>(seed % 3);
    options.zeros = seed % 5 == 0 ? 0.4 : 0.0;
    RandomOcp ocp(options, SeededRandom(seed)());
    KktSystem& system = ocp.system;
    auto solver = MakeRiccati();
    ASSERT_TRUE(solver->Analyze(system).ok());
    const Index n = system.num_steps();
    const Index m = system.num_rows();
    const Eigen::VectorXd diagonal = system.diagonal;
    const Eigen::VectorXd jacobian = ocp.jacobian.values();
    const Eigen::VectorXd hessian = ocp.hessian.values();
    const double pins = seed % 4 == 0 ? 0.2 : 0.03;
    bool regularized = false;  // In the last factorization.
    for (int pass = 0; pass < 12; ++pass) {
      SCOPED_TRACE("seed " + std::to_string(seed) + " pass " +
                   std::to_string(pass));
      system.same_rows = pass > 0 && !regularized && ocp.Chance(0.3);
      regularized = false;
      if (!system.same_rows) {
        ocp.jacobian.values() = jacobian;
        if (ocp.Chance(0.5)) ocp.jacobian.values() *= ocp.Uniform(0.1, 3.0);
        for (Index i = 0; i < m; ++i) {
          bool dynamics = false;
          Index stage = -1;
          for (size_t k = 0; k < ocp.offsets->stages.size(); ++k) {
            const StageOffsets& s = ocp.offsets->stages[k];
            dynamics |= i >= s.dynamics && i < s.dynamics + s.num_dynamics;
            if (i == s.constraints + 1 && s.num_constraints == 2)
              stage = static_cast<Index>(k);
          }
          constexpr RowKind kKinds[] = {RowKind::kExact, RowKind::kRegularized,
                                        RowKind::kRegularized,
                                        RowKind::kInactive};
          RowKind kind = kKinds[ocp.Integer(0, 3)];
          if (dynamics) {
            kind = ocp.Chance(0.1) ? RowKind::kRegularized : RowKind::kExact;
          }
          if (i < ocp.offsets->num_initial_rows) kind = RowKind::kExact;
          system.kinds[i] = kind;
          system.d[i] = kind == RowKind::kExact ? 0.0 : ocp.Uniform(0.1, 2.0);
          if (stage >= 0 && ocp.Chance(0.05)) {  // A redundant row.
            auto block = ocp.jacobian.stage(stage);
            const Index row = block.rows() - 1;
            block.row(row) = 2.0 * block.row(row - 1);
          }
        }
        system.pinned.clear();
        if (ocp.Chance(0.6)) {
          system.pinned.assign(n, 0);
          for (unsigned char& p : system.pinned) p = ocp.Chance(pins);
        }
      }
      ocp.hessian.values() = hessian * ocp.Uniform(0.5, 2.0);
      system.diagonal = diagonal;
      if (ocp.Chance(0.4)) {
        system.diagonal[ocp.Integer(0, static_cast<int>(n) - 1)] -=
            ocp.Uniform(0.0, 6.0);
      }
      auto reference = MakeReferenceKktSolver();
      ASSERT_TRUE(reference->Analyze(system).ok());
      const FactorStatus expected = reference->Factor(system).status;
      const FactorStatus status = solver->Factor(system).status;
      if (status != expected && status != FactorStatus::kOk &&
          expected != FactorStatus::kOk) {
        // Each may see another of two defects first. This removes one.
        system.dual_regularization = 1e-8;
        system.same_rows = false;
        regularized = true;
        const FactorStatus second = solver->Factor(system).status;
        EXPECT_EQ(second, FactorStatus::kWrongInertia);
        EXPECT_EQ(reference->Factor(system).status, second);
        system.dual_regularization = 0.0;
        continue;
      }
      ASSERT_EQ(static_cast<int>(status), static_cast<int>(expected));
      ok += status == FactorStatus::kOk;
      singular += status == FactorStatus::kSingular;
      wrong_inertia += status == FactorStatus::kWrongInertia;
      if (status != FactorStatus::kOk) continue;
      const Eigen::MatrixXd rhs = ocp.RandomMatrix(n + m, 1);
      Eigen::MatrixXd x(n + m, 1), y(n + m, 1);
      const SolveQuality quality = solver->Solve(rhs, x);
      reference->Solve(rhs, y);
      ASSERT_TRUE(quality.accurate) << quality.error;
      ASSERT_LE(quality.refinements, 3);
      ASSERT_LT((x - y).lpNorm<Eigen::Infinity>(),
                1e-5 * (1.0 + y.lpNorm<Eigen::Infinity>()));
    }
  }
  EXPECT_GT(ok, 200);
  EXPECT_GT(singular, 50);
  EXPECT_GT(wrong_inertia, 50);
}

}  // namespace
}  // namespace talweg
