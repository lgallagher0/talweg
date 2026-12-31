#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bench/common/kkt_checker.h"
#include "bench/ocp/compiled_stage.h"
#include "gtest/gtest.h"
#include "talweg/solver/presets.h"
#include "talweg/solver/solver.h"

namespace bench {
namespace {

KktPoint Evaluate(FlatOcp* flat, const std::vector<double>& x,
                  const std::vector<double>& lambda,
                  const std::vector<double>& z) {
  KktPoint point;
  point.x = x;
  point.lambda = lambda;
  point.z = z;
  point.x_lower = flat->x_lower();
  point.x_upper = flat->x_upper();
  point.c_lower = flat->c_lower();
  point.c_upper = flat->c_upper();
  point.objective = flat->Objective(x.data());
  point.gradient.resize(x.size());
  flat->Gradient(x.data(), point.gradient.data());
  point.c.resize(lambda.size());
  flat->Constraints(x.data(), point.c.data());
  point.jacobian_rows = flat->jacobian_rows();
  point.jacobian_cols = flat->jacobian_cols();
  point.jacobian_values.resize(point.jacobian_rows.size());
  flat->Jacobian(x.data(), point.jacobian_values.data());
  return point;
}

class CheckOcpTest : public testing::TestWithParam<std::string> {};

// Four multipliers per quaternion come from three per rotation, so the checker,
// which knows only the first form, must accept them and nothing else.
TEST(CheckOcpManifoldTest, AcceptsConvertedRotations) {
  std::shared_ptr<const CompiledOcp> ocp;
  try {
    ocp = CompiledOcp::LoadById("quadrotor3d_recover");
  } catch (const std::runtime_error&) {
    GTEST_SKIP() << "run bench/ocp/export.py first";
  }
  FlatOcp flat(ocp);
  const talweg::OcpProblem shape = MakeOcpProblem(ocp, nullptr, true);
  talweg::OcpProblem problem = MakeOcpProblem(ocp, nullptr, true);
  const talweg::Trajectory guess = MakeGuess(*ocp, problem);
  absl::StatusOr<talweg::Solver> solver = talweg::Solver::Create(
      std::move(problem), talweg::presets::InteriorPoint());
  ASSERT_TRUE(solver.ok()) << solver.status();
  talweg::SolveResult result = solver->Solve(guess);
  const auto passes = [&] {
    std::vector<double> x, lambda, z;
    ToFlat(flat, shape, result.solution, &x, &lambda, &z);
    return IsKktPoint(ComputeKktResiduals(Evaluate(&flat, x, lambda, z)), 1e-6);
  };
  EXPECT_TRUE(passes());
  // Any wrong multiplier of a position, velocity or terminal row shows up.
  const talweg::Index middle = 12 + 20 * 12;
  for (const talweg::Index row :
       {middle, middle + 8, middle + 10, result.solution.lambda.size() - 1}) {
    result.solution.lambda[row] += 1e-2;
    EXPECT_FALSE(passes()) << row;
    result.solution.lambda[row] -= 1e-2;
  }
  result.solution.x[13 + 4 + 3] += 1e-2;  // A quaternion.
  EXPECT_FALSE(passes());
}

// talweg's answer passes once converted, and stops passing when any one number
// in it changes.
TEST_P(CheckOcpTest, RejectsEveryDamagedAnswer) {
  std::shared_ptr<const CompiledOcp> ocp;
  try {
    ocp = CompiledOcp::LoadById(GetParam());
  } catch (const std::runtime_error&) {
    GTEST_SKIP() << "run bench/ocp/export.py first";
  }
  FlatOcp flat(ocp);
  const talweg::OcpProblem shape = MakeOcpProblem(ocp);
  talweg::OcpProblem problem = MakeOcpProblem(ocp);
  const talweg::Trajectory guess = MakeGuess(*ocp, problem);
  absl::StatusOr<talweg::Solver> solver = talweg::Solver::Create(
      std::move(problem), talweg::presets::InteriorPoint());
  ASSERT_TRUE(solver.ok()) << solver.status();
  const talweg::SolveResult result = solver->Solve(guess);
  std::vector<double> x, lambda, z;
  ToFlat(flat, shape, result.solution, &x, &lambda, &z);
  const KktPoint good = Evaluate(&flat, x, lambda, z);
  ASSERT_TRUE(IsKktPoint(ComputeKktResiduals(good), 1e-6));

  // The checker ignores z of fixed entries, so check the initial rows here.
  std::vector<double> slope = good.gradient;
  for (size_t e = 0; e < good.jacobian_values.size(); ++e) {
    slope[good.jacobian_cols[e]] +=
        good.jacobian_values[e] * lambda[good.jacobian_rows[e]];
  }
  for (talweg::Index i : shape.initial_fixed()) {
    EXPECT_NEAR(slope[i] + z[i], 0.0, 1e-4) << "initial state " << i;
  }

  const auto accepted = [&](std::vector<double>* values, size_t i,
                            double change) {
    const double old = (*values)[i];
    (*values)[i] += change;
    const bool result =
        IsKktPoint(ComputeKktResiduals(Evaluate(&flat, x, lambda, z)), 1e-6);
    (*values)[i] = old;
    return result;
  };
  for (const double change : {1e-2, -1e-2}) {
    for (size_t i = 0; i < x.size(); ++i) {
      EXPECT_FALSE(accepted(&x, i, change)) << "x " << i;
      if (flat.x_lower()[i] == flat.x_upper()[i]) continue;
      EXPECT_FALSE(accepted(&z, i, change)) << "z " << i;
    }
    for (size_t i = 0; i < lambda.size(); ++i) {
      EXPECT_FALSE(accepted(&lambda, i, change)) << "lambda " << i;
    }
  }
}

// Free initial states, parameters, bounds, inequalities at every stage.
INSTANTIATE_TEST_SUITE_P(Problems, CheckOcpTest,
                         testing::Values("pendulum", "double_oscillator",
                                         "brachistochrone", "jackson",
                                         "car_obstacles"));

}  // namespace
}  // namespace bench
