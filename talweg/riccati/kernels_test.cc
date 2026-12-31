#include "talweg/riccati/kernels.h"

#include <cstdlib>
#include <vector>

#include "Eigen/Eigenvalues"
#include "Eigen/LU"
#include "gtest/gtest.h"

namespace talweg::riccati {
namespace {

Eigen::MatrixXd Random(Index rows, Index cols) {
  return Eigen::MatrixXd::Random(rows, cols);
}
MatrixMap View(Eigen::MatrixXd& m) { return Mat(m.data(), m.rows(), m.cols()); }

// Every size up to 13 and a few larger ones, inside larger matrices.
TEST(KernelsTest, Products) {
  const std::vector<Index> sizes = {0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 24, 37};
  for (Index m : sizes) {
    for (Index n : sizes) {
      for (Index k : sizes) {
        SCOPED_TRACE(testing::Message() << m << " " << n << " " << k);
        Eigen::MatrixXd a = Random(m + 3, k + 1);
        Eigen::MatrixXd at = Random(k + 1, m + 2);
        Eigen::MatrixXd b = Random(k + 1, n + 1);
        Eigen::MatrixXd c = Random(m + 1, n + 1);
        const MatrixMap a_ = Block(View(a), 1, 1, m, k);
        const MatrixMap at_ = Block(View(at), 1, 1, k, m);
        const MatrixMap b_ = Block(View(b), 1, 1, k, n);
        Eigen::MatrixXd expected = c;
        expected.block(1, 1, m, n) -= 0.5 * a_ * b_;
        MultiplyAdd(-0.5, a_, b_, Block(View(c), 1, 1, m, n));
        EXPECT_LT((c - expected).norm(), 1e-12);
        expected.block(1, 1, m, n) += 2.0 * at_.transpose() * b_;
        TransposeMultiplyAdd(2.0, at_, b_, Block(View(c), 1, 1, m, n));
        EXPECT_LT((c - expected).norm(), 1e-12);
      }
      // Symmetric: the upper triangle must stay as it is.
      if (m == 0 || n == 0) continue;  // Eigen itself fails on these.
      Eigen::MatrixXd a = Random(m, n);
      Eigen::MatrixXd c = Random(m, m);
      Eigen::MatrixXd expected = c;
      expected.triangularView<Eigen::Lower>() += -1.5 * a * a.transpose();
      SymmetricUpdate(-1.5, View(a), View(c));
      EXPECT_LT((c - expected).norm(), 1e-12);
      Eigen::MatrixXd at = a.transpose();
      expected.triangularView<Eigen::Lower>() += 0.5 * a * a.transpose();
      TransposeMultiplyAddLower(0.5, View(at), View(at), View(c));
      EXPECT_LT((c - expected).norm(), 1e-12);
      expected.triangularView<Eigen::Lower>() += 0.5 * a * a.transpose();
      Eigen::MatrixXd work(m, m);
      MultiplyTransposedAddLower(0.5, View(a), View(a), View(c), work.data());
      EXPECT_LT((c - expected).norm(), 1e-12);
    }
  }
}

TEST(KernelsTest, PanelCholesky) {
  for (Index n = 1; n < 20; ++n) {
    for (Index k = 1; k <= n; ++k) {
      const Eigen::MatrixXd root = Random(n, n);
      const Eigen::MatrixXd m =
          root * root.transpose() + 0.1 * Eigen::MatrixXd::Identity(n, n);
      Eigen::MatrixXd l = m.leftCols(k);
      const Eigen::VectorXd scale = m.diagonal();
      double smallest;
      ASSERT_EQ(PanelCholesky(View(l), scale.data(), 1e-14, &smallest),
                PivotStatus::kOk);
      const Eigen::MatrixXd l_k = l.topRows(k).triangularView<Eigen::Lower>();
      Eigen::MatrixXd full = l;
      full.topRows(k) = l_k;
      EXPECT_LT((full * l_k.transpose() - m.leftCols(k)).norm(), 1e-12);

      const Eigen::MatrixXd x = Random(k, 3);
      Eigen::MatrixXd y = l_k * x;
      SolveLower(View(l), View(y));
      EXPECT_LT((x - y).norm(), 1e-9);
      y = l_k.transpose() * x;
      SolveLowerTransposed(View(l), View(y));
      EXPECT_LT((x - y).norm(), 1e-9);
    }
  }
}

TEST(KernelsTest, CholeskyRejectsSingularMatrices) {
  Eigen::MatrixXd m = Eigen::MatrixXd::Constant(3, 3, 1e6 / 3.0);
  const Eigen::VectorXd scale = m.diagonal();
  double smallest;
  EXPECT_EQ(PanelCholesky(View(m), scale.data(), 1e-14, &smallest),
            PivotStatus::kNotPositive);
}

// Random units between 1e-6 and 1e6.
Eigen::VectorXd PowersOfTen(Index size) {
  return Eigen::VectorXd::NullaryExpr(size, [] {
    return std::pow(10.0, std::rand() / (0.5 * RAND_MAX) * 6.0 - 6.0);
  });
}

TEST(KernelsTest, RankRevealingEliminate) {
  for (int trial = 0; trial < 200; ++trial) {
    const Index rows = 1 + std::rand() % 6;
    const Index pivots = 1 + std::rand() % 6;
    const Index cols = pivots + std::rand() % 4;
    const Index rank = std::min({rows, pivots, Index{1 + std::rand() % 4}});
    Eigen::MatrixXd m = Random(rows, cols);
    m.leftCols(pivots) = Random(rows, rank) * Random(rank, pivots);
    Eigen::MatrixXd before = m;
    Eigen::MatrixXd transform = Eigen::MatrixXd::Identity(rows, rows);
    Eigen::MatrixXd size = m.cwiseAbs();
    std::vector<int> swaps(pivots);
    std::vector<double> column_size(pivots),
        work(PivotWork(rows, cols, pivots));
    RelativeColumnSizes(View(size), pivots, column_size.data());
    ASSERT_EQ(RankRevealingEliminate({View(m), View(size)}, pivots, 1e-9,
                                     View(transform), swaps.data(),
                                     column_size.data(), work.data()),
              rank);
    for (Index r = 0; r < rank; ++r) before.col(r).swap(before.col(swaps[r]));
    EXPECT_LT((transform * before - m).norm(), 1e-8 * (1.0 + transform.norm()));
    EXPECT_LT(
        (m.topLeftCorner(rank, rank) - Eigen::MatrixXd::Identity(rank, rank))
            .norm(),
        1e-14);
    EXPECT_LT(m.block(rank, 0, rows - rank, pivots).norm(), 1e-8);
  }
}

TEST(KernelsTest, RankRevealingEliminateSetsZeroRowsAside) {
  for (int trial = 0; trial < 500; ++trial) {
    const Index rows = 1 + std::rand() % 8;
    const Index pivots = 1 + std::rand() % 8;
    const Index cols = pivots + std::rand() % 4;
    Eigen::MatrixXd m = Random(rows, cols);
    Index nonzero = 0;
    for (Index i = 0; i < rows; ++i) {
      if (std::rand() % 2 == 0) {
        m.row(i).head(pivots).setZero();
      } else {
        ++nonzero;
      }
    }
    const Index rank = std::min(nonzero, pivots);  // May be 0.
    Eigen::MatrixXd before = m;
    Eigen::MatrixXd transform(rows, rows);
    Eigen::MatrixXd size = m.cwiseAbs();
    std::vector<int> swaps(pivots);
    std::vector<double> column_size(pivots, 1.0),
        work(PivotWork(rows, cols, pivots));
    ASSERT_EQ(RankRevealingEliminate({View(m), View(size)}, pivots, 1e-11,
                                     View(transform), swaps.data(),
                                     column_size.data(), work.data()),
              rank);
    for (Index r = 0; r < rank; ++r) before.col(r).swap(before.col(swaps[r]));
    EXPECT_LT((transform * before - m).norm(), 1e-8 * (1.0 + transform.norm()));
    EXPECT_LT(m.block(rank, 0, rows - rank, pivots).norm(), 1e-8);
    EXPECT_TRUE(
        (size.bottomRightCorner(rows - rank, cols - pivots).array() >=
         0.999 * m.bottomRightCorner(rows - rank, cols - pivots).array().abs())
            .all());
  }
}

TEST(KernelsTest, SubtractBothProducts) {
  for (const Index n : {1, 3, 7, 8, 9, 30, 70}) {
    for (const Index depth : {0, 1, 4, 13}) {
      Eigen::MatrixXd a = Random(n, depth);
      Eigen::MatrixXd b = Random(n, depth);
      const Eigen::MatrixXd before = Random(n, n);
      Eigen::MatrixXd c = before;
      SubtractBothProducts(View(a), View(b), View(c));
      Eigen::MatrixXd expected = before;
      expected.triangularView<Eigen::Lower>() -=
          a * b.transpose() + b * a.transpose();
      EXPECT_LT((c - expected).norm(), 1e-12 * (1.0 + expected.norm()));
    }
  }
}

// Directly, since refinement would hide errors from the tests of whole solves.
TEST(KernelsTest, MatrixTimesVector) {
  for (Index rows = 0; rows < 20; ++rows) {
    for (Index cols = 0; cols < 14; ++cols) {
      Eigen::MatrixXd storage = Random(rows + 3, cols + 1);
      const MatrixMap a = Block(View(storage), 1, 0, rows, cols);
      const Eigen::VectorXd x = Random(rows, 1);
      const Eigen::VectorXd y = Random(cols, 1);
      Eigen::VectorXd got_y = y;
      ApplyTransposed(-0.5, a, x.data(), got_y.data());
      EXPECT_LT((got_y - (y - 0.5 * a.transpose() * x)).norm(), 1e-13);
      Eigen::VectorXd got_x = x;
      Apply(-0.5, a, y.data(), got_x.data());
      EXPECT_LT((got_x - (x - 0.5 * a * y)).norm(), 1e-13);
    }
  }
}

TEST(KernelsTest, SparseProducts) {
  const Index rows = 13, cols = 20, first = 6, count = 9;
  Eigen::MatrixXd a = Random(rows, cols);
  std::vector<int> start(cols + 1), row(a.size());
  std::vector<double> value(a.size());
  SparseColumns s{0, start.data(), row.data(), value.data()};
  EXPECT_FALSE(FindSparseColumns(View(a), first, count, &s));
  for (Index j = 0; j < cols; ++j) {
    for (Index i = 0; i < rows; ++i) {
      if ((3 * i + 5 * j) % 11 != 0) a(i, j) = 0.0;
    }
  }
  ASSERT_TRUE(FindSparseColumns(View(a), first, count, &s));
  Eigen::MatrixXd reordered(rows, cols);
  reordered << a.middleCols(first, count), a.leftCols(first),
      a.rightCols(cols - first - count);
  Eigen::MatrixXd b = Random(7, rows);
  Eigen::MatrixXd c = Eigen::MatrixXd::Zero(7, cols);
  MultiplyAdd(View(b), s, View(c));
  EXPECT_LT((c - b * reordered).norm(), 1e-13);
  const Eigen::MatrixXd root = Random(rows, rows);
  const Eigen::MatrixXd p = root + root.transpose();
  Eigen::MatrixXd w_transposed = (p * reordered).transpose();
  Eigen::MatrixXd m = Eigen::MatrixXd::Zero(cols, cols);
  TransposeMultiplyAddLower(s, View(w_transposed), View(m));
  Eigen::MatrixXd error = m - reordered.transpose() * p * reordered;
  error.triangularView<Eigen::StrictlyUpper>().setZero();
  EXPECT_LT(error.norm(), 1e-13);
}

TEST(KernelsTest, SelectIndependentRows) {
  for (int trial = 0; trial < 200; ++trial) {
    const Index rows = 1 + std::rand() % 8;
    const Index cols = 1 + std::rand() % 6;
    const Index rank = std::min({rows, cols, Index{1 + std::rand() % 4}});
    const Eigen::MatrixXd m = Random(rows, rank) * Random(rank, cols);
    Eigen::MatrixXd copy =
        PowersOfTen(rows).asDiagonal() * m * PowersOfTen(cols).asDiagonal();
    Eigen::MatrixXd size = copy.cwiseAbs();
    std::vector<int> selected(rows);
    std::vector<double> column_size(cols), work(PivotWork(rows, cols, cols));
    ASSERT_EQ(
        SelectIndependentRows({View(copy), View(size)}, 1e-9, selected.data(),
                              column_size.data(), work.data()),
        rank);
    Eigen::MatrixXd chosen(rank, cols);
    for (Index i = 0; i < rank; ++i) chosen.row(i) = m.row(selected[i]);
    Eigen::FullPivLU<Eigen::MatrixXd> lu(chosen);
    lu.setThreshold(1e-11);
    EXPECT_EQ(lu.rank(), rank);
  }
}

TEST(KernelsTest, FactorIndefinite) {
  for (int trial = 0; trial < 500; ++trial) {
    const Index n = 1 + std::rand() % 9;
    const Eigen::MatrixXd root = Random(n, n);
    Eigen::MatrixXd k = root + root.transpose();
    // Zero diagonals need 2x2 pivots.
    if (trial % 2 == 0) k.diagonal().setZero();
    if (n == 1) k(0, 0) = -2.0;
    const Eigen::VectorXd values =
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(k).eigenvalues();
    const Eigen::MatrixXd original = k;
    std::vector<double> d(2 * n), work(3 * n);
    std::vector<int> order(n);
    IndefiniteFactor factor;
    Index positive, negative;
    FactorIndefinite(View(k), d.data(), order.data(), work.data(), &factor,
                     &positive, &negative);
    EXPECT_EQ(positive, (values.array() > 0.0).count());
    EXPECT_EQ(negative, (values.array() < 0.0).count());
    const Eigen::MatrixXd x = Random(n, 2);
    Eigen::MatrixXd b = original * x;
    SolveIndefinite(factor, View(b));
    EXPECT_LT((x - b).norm(), 1e-11 / values.cwiseAbs().minCoeff());
  }
}

}  // namespace
}  // namespace talweg::riccati
