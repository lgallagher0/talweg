#include "bench/ocp/compiled_stage.h"

#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "talweg/core/random_test_util.h"
#include "talweg/problem/check_derivatives.h"

namespace bench {
namespace {

using talweg::MatrixRef;

// Adds up everything talweg's stages report and compares with FlatOcp, whose
// derivatives check_ocp_solution --derivatives compares with differences.
class CompiledStageTest : public testing::TestWithParam<std::string> {};

TEST_P(CompiledStageTest, MatchesFlatProblem) {
  std::shared_ptr<const CompiledOcp> ocp;
  try {
    ocp = CompiledOcp::LoadById(GetParam());
  } catch (const std::runtime_error&) {
    GTEST_SKIP() << "run bench/ocp/export.py first";
  }
  FlatOcp flat(ocp);
  const talweg::OcpProblem problem = MakeOcpProblem(ocp);
  ASSERT_TRUE(problem.Validate().ok()) << problem.Validate();
  talweg::Trajectory at = MakeGuess(*ocp, problem);
  ASSERT_EQ(at.x.size(), flat.num_variables());
  EXPECT_EQ(std::vector<double>(at.x.begin(), at.x.end()), flat.x_start());

  std::mt19937 random = talweg::SeededRandom(1);
  talweg::Normal normal(0.0, 0.1);
  for (double& value : at.x) value += normal(random);
  const int n = flat.num_variables(), m = flat.num_constraints();
  std::vector<double> lambda(m);
  for (double& value : lambda) value = normal(random);

  double objective = 0.0;
  Eigen::VectorXd gradient = Eigen::VectorXd::Zero(n), rows(m);
  Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(m, n);
  Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(n, n);
  for (int k = 0; k <= ocp->horizon(); ++k) {
    const std::unique_ptr<talweg::Stage> stage = problem.stage(k).Clone();
    const StageFunctions& f = ocp->stage(k);
    const talweg::StagePoint point{k, at.state(k), at.control(k),
                                   at.parameters()};
    const int size = f.num_variables();
    std::vector<int> columns;
    for (int i = 0; i < size; ++i) {
      const int own = f.num_states + f.num_controls;
      columns.push_back(i < own ? flat.state_offset(k) + i
                                : flat.parameter_offset() + i - own);
    }
    Eigen::VectorXd residuals(f.num_residuals), stage_gradient(size);
    Eigen::MatrixXd residual_jacobian =
        Eigen::MatrixXd::Zero(f.num_residuals, size);
    MatrixRef residual_view(residual_jacobian);
    stage_gradient.setZero();
    talweg::VectorRef gradient_view(stage_gradient);
    stage->Residuals(point, residuals, &residual_view);
    objective += stage->Cost(point, &gradient_view);
    objective += residuals.squaredNorm() / 2;
    gradient(columns) +=
        stage_gradient + residual_jacobian.transpose() * residuals;

    // One larger block, to check that strides are respected.
    const int gaps = flat.constraint_offset(k) - flat.gap_offset(k);
    Eigen::MatrixXd block =
        Eigen::MatrixXd::Zero(gaps + f.num_constraints, size);
    MatrixRef view(block);
    MatrixRef dynamics_view = view.Block(0, 0, gaps, size);
    MatrixRef constraint_view = view.Block(gaps, 0, f.num_constraints, size);
    if (gaps > 0) {
      stage->Dynamics(point, rows.segment(flat.gap_offset(k), gaps),
                      &dynamics_view);
      rows.segment(flat.gap_offset(k), gaps) -= at.state(k + 1);
      jacobian.block(flat.gap_offset(k), flat.state_offset(k + 1), gaps, gaps)
          .diagonal()
          .setConstant(-1.0);
    }
    stage->Constraints(
        point, rows.segment(flat.constraint_offset(k), f.num_constraints),
        &constraint_view);
    for (int j = 0; j < size; ++j) {
      jacobian.col(columns[j]).segment(flat.gap_offset(k), block.rows()) +=
          block.col(j);
    }

    // Old contents must not matter.
    Eigen::MatrixXd stage_hessian = Eigen::MatrixXd::Constant(size, size, 7.0);
    const Eigen::Map<const Eigen::VectorXd> all(lambda.data(), m);
    stage->LagrangianHessian(
        point,
        {.cost_scale = 0.5,
         .dynamics = all.segment(flat.gap_offset(k), gaps),
         .constraints =
             all.segment(flat.constraint_offset(k), f.num_constraints)},
        stage_hessian);
    stage_hessian += 0.5 * residual_jacobian.transpose() * residual_jacobian;
    Eigen::MatrixXd curvature = Eigen::MatrixXd::Zero(size, size);
    stage->ResidualHessian(point, 0.5 * residuals, curvature);
    stage_hessian += curvature;
    for (int j = 0; j < size; ++j) {
      for (int i = j; i < size; ++i) {
        hessian(columns[i], columns[j]) += stage_hessian(i, j);
      }
    }
  }

  const double* x = at.x.data();
  EXPECT_NEAR(objective, flat.Objective(x), 1e-12 * std::abs(objective));
  Eigen::VectorXd expected_gradient(n), expected_rows(m);
  flat.Gradient(x, expected_gradient.data());
  flat.Constraints(x, expected_rows.data());
  EXPECT_TRUE(gradient.isApprox(expected_gradient, 1e-12));
  EXPECT_TRUE(rows.isApprox(expected_rows, 1e-12));

  std::vector<double> values(flat.jacobian_rows().size());
  flat.Jacobian(x, values.data());
  Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(m, n);
  for (size_t e = 0; e < values.size(); ++e) {
    expected(flat.jacobian_rows()[e], flat.jacobian_cols()[e]) += values[e];
  }
  EXPECT_TRUE(jacobian.isApprox(expected, 1e-12));

  values.resize(flat.hessian_rows().size());
  flat.LagrangianHessian(x, 0.5, lambda.data(), values.data());
  expected = Eigen::MatrixXd::Zero(n, n);
  for (size_t e = 0; e < values.size(); ++e) {
    expected(flat.hessian_rows()[e], flat.hessian_cols()[e]) += values[e];
  }
  EXPECT_TRUE(hessian.isApprox(expected, 1e-12));
}

// Fixed and free initial states, parameters, both kinds of cost, constraints.
INSTANTIATE_TEST_SUITE_P(Problems, CompiledStageTest,
                         testing::Values("mpc_arm6@7", "mpc_quadrotor@7",
                                         "mpc_go2@9", "pendulum",
                                         "brachistochrone", "jackson",
                                         "car_obstacles", "double_oscillator",
                                         "pendulum-lifted_midpoint"),
                         [](const auto& info) {
                           std::string name = info.param;
                           for (char& c : name)
                             c = c == '-' || c == '@' ? '_' : c;
                           return name;
                         });

// The same problem with its quaternions as rotations, by differences.
TEST(ManifoldStageTest, DerivativesByStep) {
  std::shared_ptr<const CompiledOcp> ocp;
  try {
    ocp = CompiledOcp::LoadById("quadrotor3d_obstacles");
  } catch (const std::runtime_error&) {
    GTEST_SKIP() << "run bench/ocp/export.py first";
  }
  ASSERT_EQ(ocp->quaternions(), std::vector<int>{3});
  talweg::OcpProblem problem = MakeOcpProblem(ocp, nullptr, true);
  ASSERT_TRUE(problem.Validate().ok()) << problem.Validate();
  EXPECT_EQ(problem.stage(0).structure().state->tangent_size(), 12);
  talweg::Trajectory at = MakeGuess(*ocp, problem);
  std::mt19937 random = talweg::SeededRandom(1);
  talweg::Normal normal(0.0, 0.3);
  for (int k = 0; k <= ocp->horizon(); ++k) {
    const talweg::Manifold& state = *problem.stage(k).structure().state;
    Eigen::VectorXd step(state.tangent_size());
    for (double& value : step) value = normal(random);
    state.Integrate(at.state(k), step, at.state(k));
    for (double& value : at.control(k)) value += normal(random);
  }
  const auto errors = talweg::CheckDerivatives(problem, at);
  ASSERT_TRUE(errors.ok()) << errors.status();
  EXPECT_TRUE(errors->empty()) << talweg::ToString(*errors);
}

}  // namespace
}  // namespace bench
