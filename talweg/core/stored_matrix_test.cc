#include "talweg/core/stored_matrix.h"

#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "talweg/core/allocation_test_util.h"

namespace talweg {
namespace {

using ::testing::ElementsAre;

// Three stages of different sizes, the last one without controls.
OcpLayout SmallLayout() {
  return {.num_initial_rows = 1,
          .num_parameters = 2,
          .stages = {{.num_states = 2,
                      .num_controls = 1,
                      .num_constraints = 1,
                      .num_residuals = 2},
                     {.num_states = 3, .num_controls = 2},
                     {.num_states = 1,
                      .num_controls = 0,
                      .num_constraints = 2,
                      .num_residuals = 1}}};
}

void ExpectMultiplies(const StoredMatrix& m) {
  const Eigen::MatrixXd dense = m.ToDense();
  const Eigen::VectorXd x = Eigen::VectorXd::Random(m.cols());
  const Eigen::VectorXd w = Eigen::VectorXd::Random(m.rows());
  Eigen::VectorXd y = Eigen::VectorXd::Random(m.rows());
  Eigen::VectorXd expected = y - 1.5 * dense * x;
  m.MultiplyAdd(-1.5, x, y);
  EXPECT_LT((y - expected).norm(), 1e-13);
  Eigen::VectorXd t = Eigen::VectorXd::Random(m.cols());
  expected = t + 0.5 * dense.transpose() * w;
  m.TransposeMultiplyAdd(0.5, w, t);
  EXPECT_LT((t - expected).norm(), 1e-13);

  Eigen::VectorXd rows = Eigen::VectorXd::Random(m.rows());
  Eigen::VectorXd cols = Eigen::VectorXd::Random(m.cols());
  const Eigen::VectorXd expected_rows = rows + dense * x;
  const Eigen::VectorXd expected_cols = cols - dense.transpose() * w;
  m.ApplyBoth(x, w, rows, cols);
  EXPECT_LT((rows - expected_rows).norm(), 1e-13);
  EXPECT_LT((cols - expected_cols).norm(), 1e-13);
}

TEST(OcpOffsetsTest, FollowTheDocumentedOrder) {
  const OcpOffsets ocp(SmallLayout());
  EXPECT_EQ(ocp.num_steps, 3 + 5 + 1 + 2);
  EXPECT_EQ(ocp.parameters, 9);
  EXPECT_EQ(ocp.num_rows, 1 + (3 + 1) + (1 + 0) + (0 + 2));
  EXPECT_EQ(ocp.stages[0].dynamics, 1);
  EXPECT_EQ(ocp.stages[0].constraints, 4);
  EXPECT_EQ(ocp.stages[1].dynamics, 5);
  EXPECT_EQ(ocp.stages[2].num_dynamics, 0);
  EXPECT_EQ(ocp.stages[2].constraints, 6);
  EXPECT_EQ(ocp.stages[2].residuals, 2);
}

TEST(StoredMatrixTest, Dense) {
  StoredMatrix m = StoredMatrix::Dense(3, 4);
  const MatrixRef ref = m.ref();
  ref(2, 1) = 5.0;
  ref.dense().col(3).setOnes();
  EXPECT_EQ(m.ToDense()(2, 1), 5.0);
  EXPECT_EQ(m.ToDense().sum(), 8.0);
  m.values().setRandom();
  ExpectMultiplies(m);
}

TEST(StoredMatrixTest, SymmetricDenseIgnoresTheUpperTriangle) {
  StoredMatrix m = StoredMatrix::Dense(4, 4, /*symmetric=*/true);
  m.values().setRandom();
  const Eigen::MatrixXd dense = m.ToDense();
  EXPECT_EQ(dense, dense.transpose());
  EXPECT_EQ(dense(3, 0), m.values()[3]);
  ExpectMultiplies(m);
}

TEST(StoredMatrixTest, SparseKeepsTheUsersOrder) {
  StoredMatrix m =
      StoredMatrix::Sparse(3, 3, {{{2, 1}, {0, 0}, {1, 1}, {0, 2}}});
  const MatrixRef ref = m.ref();
  ref(2, 1) = 1.0;
  ref(0, 0) = 2.0;
  ref(1, 1) = 3.0;
  ref(0, 2) = 4.0;
  EXPECT_THAT(ref.values(), ElementsAre(1.0, 2.0, 3.0, 4.0));
  EXPECT_THAT(m.index().row, ElementsAre(0, 1, 2, 0));
  EXPECT_THAT(m.index().position, ElementsAre(1, 2, 0, 3));
  ExpectMultiplies(m);
}

TEST(StoredMatrixTest, RepeatedEntriesAreSummed) {
  StoredMatrix m = StoredMatrix::Sparse(2, 2, {{{1, 0}, {0, 0}, {1, 0}}},
                                        /*symmetric=*/true);
  m.values() << 1.0, 2.0, 4.0;
  Eigen::Matrix2d expected;
  expected << 2.0, 5.0, 5.0, 0.0;
  EXPECT_EQ(m.ToDense(), expected);
  EXPECT_EQ(m.index().Find(1, 0), 0);
  EXPECT_EQ(m.index().Find(0, 1), -1);
  ExpectMultiplies(m);
}

TEST(StoredMatrixTest, OcpJacobianBlocksMatchTheGlobalMatrix) {
  const auto ocp = std::make_shared<OcpOffsets>(SmallLayout());
  StoredMatrix m = StoredMatrix::OcpJacobian(ocp);
  EXPECT_EQ(m.initial().rows(), 1);
  EXPECT_EQ(m.stage(0).rows(), 4);
  EXPECT_EQ(m.stage(0).cols(), 5);
  EXPECT_EQ(m.next_state(1).cols(), 1);
  EXPECT_EQ(m.next_state(2).size(), 0);
  m.values().setRandom();
  ExpectMultiplies(m);

  // Everything outside the blocks is zero.
  Eigen::MatrixXd rest = m.ToDense();
  rest.topLeftCorner(1, 2) -= m.initial();
  for (Index k = 0; k < 3; ++k) {
    const StageOffsets& s = ocp->stages[k];
    const Index n = s.nx + s.nu;
    const Index rows = m.stage(k).rows();
    rest.block(s.dynamics, s.x, rows, n) -= m.stage(k).leftCols(n);
    rest.block(s.dynamics, ocp->parameters, rows, 2) -= m.stage(k).rightCols(2);
    if (k < 2) {
      rest.block(s.dynamics, ocp->stages[k + 1].x, s.num_dynamics,
                 s.num_dynamics) -= m.next_state(k);
    }
  }
  EXPECT_EQ(rest.cwiseAbs().maxCoeff(), 0.0);

  // User code of an Nlp reaches the same memory.
  m.ref()(5, 4) = 42.0;  // The dynamics of stage 1, second entry of x_1.
  EXPECT_EQ(m.stage(1)(0, 1), 42.0);
}

TEST(StoredMatrixTest, OcpHessianSumsParameterBlocks) {
  const auto ocp = std::make_shared<OcpOffsets>(SmallLayout());
  StoredMatrix m = StoredMatrix::OcpHessian(ocp);
  m.values().setRandom();
  const Eigen::MatrixXd dense = m.ToDense();
  EXPECT_DOUBLE_EQ(dense(10, 9),
                   m.stage(0)(4, 3) + m.stage(1)(6, 5) + m.stage(2)(2, 1));
  EXPECT_EQ(dense(9, 3), m.stage(1)(5, 0));
  EXPECT_EQ(dense(3, 0), 0.0);
  ExpectMultiplies(m);
  EXPECT_EQ(&m.ref()(10, 9), &m.stage(0)(4, 3));
}

TEST(StoredMatrixTest, OcpResidualJacobian) {
  const auto ocp = std::make_shared<OcpOffsets>(SmallLayout());
  StoredMatrix m = StoredMatrix::OcpResidualJacobian(ocp);
  m.values().setRandom();
  EXPECT_EQ(m.rows(), 3);
  EXPECT_EQ(m.ToDense()(2, 8), m.stage(2)(0, 0));
  ExpectMultiplies(m);
}

// Blocks are multiplied by several columns at a time, with the rest one by one.
TEST(StoredMatrixTest, MultipliesBlocksOfEverySize) {
  for (int size = 1; size <= 19; ++size) {
    SCOPED_TRACE(size);
    OcpLayout layout{.num_initial_rows = size, .num_parameters = size % 3};
    layout.stages = {{size, size / 2, size, size / 3}, {size, 0, size, 0}};
    const auto ocp = std::make_shared<OcpOffsets>(layout);
    for (StoredMatrix m :
         {StoredMatrix::OcpHessian(ocp), StoredMatrix::OcpJacobian(ocp),
          StoredMatrix::OcpResidualJacobian(ocp)}) {
      m.values().setRandom();
      ExpectMultiplies(m);
    }
  }
}

TEST(StoredMatrixTest, KnowsADiagonalNextStateUntilSomebodyMayWrite) {
  const auto ocp = std::make_shared<OcpOffsets>(SmallLayout());
  StoredMatrix m = StoredMatrix::OcpJacobian(ocp);
  m.values().setRandom();
  for (Index k = 0; k < 2; ++k) {
    EXPECT_FALSE(m.next_is_diagonal(k));
    auto next = m.next_state(k);
    next.setZero();
    next.diagonal().setRandom();
    m.SetNextIsDiagonal(k);
  }
  ExpectMultiplies(m);
  EXPECT_TRUE(StoredMatrix(m).next_is_diagonal(1));
  EXPECT_TRUE(m.next_is_diagonal(0));
  m.next_state(0)(1, 0) = 3.0;
  EXPECT_FALSE(m.next_is_diagonal(0));
  EXPECT_TRUE(m.next_is_diagonal(1));
  ExpectMultiplies(m);
  m.values()[0] = 1.0;
  EXPECT_FALSE(m.next_is_diagonal(1));
  m.SetNextIsDiagonal(1);
  m.ref();
  EXPECT_FALSE(m.next_is_diagonal(1));
}

TEST(StoredMatrixTest, ThreadsCanAskForTheIndexAtOnce) {
  const auto ocp = std::make_shared<OcpOffsets>(SmallLayout());
  const StoredMatrix m = StoredMatrix::OcpJacobian(ocp);
  const StoredMatrix copy = m;
  const SparseIndex* seen[4] = {};
  std::vector<std::thread> threads;
  for (int i = 0; i < 4; ++i) {
    threads.emplace_back(
        [&, i] { seen[i] = i % 2 == 0 ? &m.index() : &copy.index(); });
  }
  for (std::thread& thread : threads) thread.join();
  for (const SparseIndex* index : seen) EXPECT_EQ(index, &m.index());
}

TEST(StoredMatrixTest, CopiesAreIndependent) {
  const auto ocp = std::make_shared<OcpOffsets>(SmallLayout());
  StoredMatrix a = StoredMatrix::OcpJacobian(ocp);
  StoredMatrix b = a;
  const StoredMatrix c = std::move(a);
  b.ref()(0, 0) = 7.0;
  EXPECT_EQ(c.ToDense()(0, 0), 0.0);
  EXPECT_EQ(b.initial()(0, 0), 7.0);
}

TEST(StoredMatrixTest, DoesNotAllocateWhenMultiplying) {
  const auto ocp = std::make_shared<OcpOffsets>(SmallLayout());
  const StoredMatrix sparse = StoredMatrix::OcpHessian(ocp);
  const StoredMatrix dense = StoredMatrix::Dense(11, 11, /*symmetric=*/true);
  const Eigen::VectorXd x = Eigen::VectorXd::Ones(11);
  Eigen::VectorXd y = x;
  const StoredMatrix jacobian = StoredMatrix::OcpJacobian(ocp);
  const Eigen::VectorXd w = Eigen::VectorXd::Ones(jacobian.rows());
  Eigen::VectorXd v = w;
  AllowEigenAllocation(false);
  jacobian.MultiplyAdd(1.0, x, v);
  jacobian.TransposeMultiplyAdd(1.0, w, y);
  sparse.MultiplyAdd(1.0, x, y);
  dense.MultiplyAdd(1.0, x, y);
  AllowEigenAllocation(true);
  EXPECT_EQ(y, x);
}

}  // namespace
}  // namespace talweg
