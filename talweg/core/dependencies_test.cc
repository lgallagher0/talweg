// Checks that every external library links and gives a right answer from C++20.

#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "Eigen/Dense"
#include "Eigen/Sparse"
#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "ceres/jet.h"
#include "daqp/api.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "mumps/dmumps_c.h"
#include "piqp/piqp.hpp"
#include "qdldl/qdldl.h"
#ifdef TALWEG_HIGHS
#include "Highs.h"
#endif
#include "talweg/core/lapack.h"

namespace talweg {
namespace {

using ::testing::DoubleNear;
using ::testing::ElementsAre;

// The symmetric indefinite system [2 1; 1 -3] x = [4; -5] has x = [1; 2].

TEST(DependenciesTest, AbseilMatchesCpp20Types) {
  static_assert(std::is_same_v<absl::string_view, std::string_view>);
  absl::StatusOr<int> error =
      absl::InvalidArgumentError(absl::StrFormat("bad %s", "size"));
  EXPECT_EQ(error.status().message(), "bad size");
  absl::flat_hash_map<std::string, int> map;
  for (int i = 0; i < 1000; ++i) map[absl::StrFormat("%d", i)] = i;
  EXPECT_EQ(map.at("123"), 123);
}

TEST(DependenciesTest, LapackBunchKaufman) {
  double a[] = {2, 1, 1, -3};
  double x[] = {4, -5};
  double work[64], off_diagonal[2];
  int pivots[2];
  EXPECT_EQ(lapack::LdlFactor(2, a, 2, off_diagonal, pivots, work, 64), 0);
  EXPECT_EQ(lapack::LdlSolve(2, 1, a, 2, off_diagonal, pivots, x, 2), 0);
  EXPECT_THAT(x, ElementsAre(DoubleNear(1, 1e-14), DoubleNear(2, 1e-14)));
}

TEST(DependenciesTest, Mumps) {
  DMUMPS_STRUC_C id = {};
  id.par = 1;
  id.sym = 2;
  id.comm_fortran = -987654;  // MPI_COMM_WORLD of the sequential stub.
  id.job = -1;
  dmumps_c(&id);
  for (int i = 0; i < 4; ++i) id.icntl[i] = 0;
  id.icntl[6] = 5;  // METIS.
  int rows[] = {1, 2, 2};
  int cols[] = {1, 1, 2};
  double values[] = {2, 1, -3};
  double x[] = {4, -5};
  id.n = 2;
  id.nnz = 3;
  id.irn = rows;
  id.jcn = cols;
  id.a = values;
  id.rhs = x;
  id.job = 6;
  dmumps_c(&id);
  EXPECT_EQ(id.infog[0], 0);
  EXPECT_EQ(id.infog[11], 1) << "negative eigenvalues";
  EXPECT_THAT(x, ElementsAre(DoubleNear(1, 1e-14), DoubleNear(2, 1e-14)));
  id.job = -2;
  dmumps_c(&id);
}

TEST(DependenciesTest, QdldlUsesEigenIndices) {
  static_assert(std::is_same_v<QDLDL_int, int>);
  int col_starts[] = {0, 1, 3};
  int rows[] = {0, 0, 1};
  double values[] = {2, 1, -3};
  int work[6], l_counts[2], tree[2];
  ASSERT_EQ(QDLDL_etree(2, col_starts, rows, work, l_counts, tree), 1);
  int l_starts[3], l_rows[1];
  double l_values[1], d[2], d_inverse[2], float_work[2];
  QDLDL_bool bool_work[2];
  EXPECT_EQ(
      QDLDL_factor(2, col_starts, rows, values, l_starts, l_rows, l_values, d,
                   d_inverse, l_counts, tree, bool_work, work, float_work),
      1)
      << "positive eigenvalues";
  double x[] = {4, -5};
  QDLDL_solve(2, l_starts, l_rows, l_values, d_inverse, x);
  EXPECT_THAT(x, ElementsAre(DoubleNear(1, 1e-14), DoubleNear(2, 1e-14)));
}

// minimize (x - 1)^2 / 2 + (y - 2)^2 / 2  subject to  x + y <= 1.
TEST(DependenciesTest, Piqp) {
  Eigen::MatrixXd hessian = Eigen::MatrixXd::Identity(2, 2);
  Eigen::VectorXd gradient(2);
  gradient << -1, -2;
  Eigen::MatrixXd row = Eigen::MatrixXd::Ones(1, 2);
  Eigen::VectorXd lower = Eigen::VectorXd::Constant(1, -1e30);
  Eigen::VectorXd upper = Eigen::VectorXd::Ones(1);
  piqp::DenseSolver<double> solver;
  solver.setup(hessian, gradient, piqp::nullopt, piqp::nullopt, row, lower,
               upper);
  EXPECT_EQ(solver.solve(), piqp::Status::PIQP_SOLVED);
  EXPECT_NEAR(solver.result().x[0], 0, 1e-6);
  EXPECT_NEAR(solver.result().x[1], 1, 1e-6);
}

TEST(DependenciesTest, Daqp) {
  double hessian[] = {1, 0, 0, 1};
  double gradient[] = {-1, -2};
  double row[] = {1, 1};
  double upper[] = {1};
  double lower[] = {-1e30};
  int sense[] = {0};
  DAQPProblem qp = {};
  qp.n = 2;
  qp.m = 1;
  qp.H = hessian;
  qp.f = gradient;
  qp.A = row;
  qp.bupper = upper;
  qp.blower = lower;
  qp.sense = sense;
  double x[2], multipliers[1];
  DAQPResult result = {};
  result.x = x;
  result.lam = multipliers;
  daqp_quadprog(&result, &qp, nullptr);
  EXPECT_EQ(result.exitflag, DAQP_EXIT_OPTIMAL);
  EXPECT_THAT(x, ElementsAre(DoubleNear(0, 1e-9), DoubleNear(1, 1e-9)));
}

// minimize -x - 2 y  subject to  x + y <= 1,  0 <= x, y.
TEST(DependenciesTest, Highs) {
#ifndef TALWEG_HIGHS
  GTEST_SKIP() << "built without HiGHS";
#else
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.addVar(0, highs.getInfinity());
  highs.addVar(0, highs.getInfinity());
  highs.changeColCost(0, -1);
  highs.changeColCost(1, -2);
  int columns[] = {0, 1};
  double row[] = {1, 1};
  highs.addRow(-highs.getInfinity(), 1, 2, columns, row);
  ASSERT_EQ(highs.run(), HighsStatus::kOk);
  EXPECT_NEAR(highs.getInfo().objective_function_value, -2, 1e-9);
#endif
}

TEST(DependenciesTest, Jet) {
  using Jet = ceres::Jet<double, 2>;
  Jet y = Jet(3, 0) * sin(Jet(0, 1));
  EXPECT_EQ(y.v, Eigen::Vector2d(0, 3));
}

}  // namespace
}  // namespace talweg
