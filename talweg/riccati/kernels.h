// The dense operations the Riccati recursion is made of, on Eigen maps.
//
// None of them allocates. Symmetric results are written to the lower triangle.

#pragma once

#include "talweg/core/types.h"

namespace talweg::riccati {

using MatrixMap = Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
// Also converts from MatrixMap, which Eigen's own type does not.
class ConstMatrixMap
    : public Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> {
 public:
  using Base = Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
  using Base::Base;
  ConstMatrixMap(const Base& m) : Base(m) {}
  ConstMatrixMap(const MatrixMap& m)
      : Base(m.data(), m.rows(), m.cols(),
             Eigen::OuterStride<>(m.outerStride())) {}
};
using VectorMap = Eigen::Map<Eigen::VectorXd>;
using ConstVectorMap = Eigen::Map<const Eigen::VectorXd>;

inline MatrixMap Mat(double* data, Index rows, Index cols) {
  return MatrixMap(data, rows, cols, Eigen::OuterStride<>(rows));
}
inline ConstMatrixMap Mat(const double* data, Index rows, Index cols) {
  return ConstMatrixMap(data, rows, cols, Eigen::OuterStride<>(rows));
}
inline MatrixMap Block(const MatrixMap& m, Index i, Index j, Index rows,
                       Index cols) {
  return MatrixMap(const_cast<double*>(m.data()) + i + j * m.outerStride(),
                   rows, cols, Eigen::OuterStride<>(m.outerStride()));
}
inline ConstMatrixMap Block(const ConstMatrixMap& m, Index i, Index j,
                            Index rows, Index cols) {
  return ConstMatrixMap(m.data() + i + j * m.outerStride(), rows, cols,
                        Eigen::OuterStride<>(m.outerStride()));
}

enum class PivotStatus { kOk, kNotPositive, kNotFinite };

// c += scale * a * b.
void MultiplyAdd(double scale, const ConstMatrixMap& a, const ConstMatrixMap& b,
                 MatrixMap c);
// The nonzeros of a matrix by column.
struct SparseColumns {
  Index cols = 0;
  int* start = nullptr;  // cols + 1 of them.
  int* row = nullptr;
  double* value = nullptr;
};

// Fills `s`, whose arrays have room for all entries of `a`, if few enough of
// them are nonzero to make the products below worthwhile. The `count` columns
// from `first` on come first in `s`.
bool FindSparseColumns(const ConstMatrixMap& a, Index first, Index count,
                       SparseColumns* s);
// c += a * s.
void MultiplyAdd(const ConstMatrixMap& a, const SparseColumns& s, MatrixMap c);
// c += s' * b' for a symmetric result, lower triangle only.
void TransposeMultiplyAddLower(const SparseColumns& s,
                               const ConstMatrixMap& b_transposed, MatrixMap c);

// c += scale * a' * b.
void TransposeMultiplyAdd(double scale, const ConstMatrixMap& a,
                          const ConstMatrixMap& b, MatrixMap c);
// The same for a square result that is known to be symmetric.
void TransposeMultiplyAddLower(double scale, const ConstMatrixMap& a,
                               const ConstMatrixMap& b, MatrixMap c);
// c += scale * a * b' for a square result that is known to be symmetric. `work`
// has room for a matrix of its size.
void MultiplyTransposedAddLower(double scale, const ConstMatrixMap& a,
                                const ConstMatrixMap& b, MatrixMap c,
                                double* work);
// c -= a * b' + b * a'.
void SubtractBothProducts(const ConstMatrixMap& a, const ConstMatrixMap& b,
                          MatrixMap c);
// c += scale * a * a'.
void SymmetricUpdate(double scale, const ConstMatrixMap& a, MatrixMap c);

// y += scale * a * x and y += scale * a' * x.
void Apply(double scale, const ConstMatrixMap& a, const double* x, double* y);
void ApplyTransposed(double scale, const ConstMatrixMap& a, const double* x,
                     double* y);

// Copies the lower triangle to the upper one.
void Mirror(MatrixMap m);

// Factors the leading square block of `m` as L L' and replaces the rows below
// it by themselves times L^-T. What is above the diagonal is lost. Pivot j has
// to exceed tolerance * scale[j]. `smallest` is the smallest pivot, before its
// square root.
PivotStatus PanelCholesky(MatrixMap m, const double* scale, double tolerance,
                          double* smallest);

// x = L^-1 x and x = L^-T x, for the leading square block of `l`.
void SolveLower(const ConstMatrixMap& l, MatrixMap x);
void SolveLowerTransposed(const ConstMatrixMap& l, MatrixMap x);

// Entries of exact rows, with what decides whether they are zero. `size` holds
// the sum of the magnitudes of the terms that each entry was computed from. An
// entry counts as zero if its terms cancelled down to `tolerance` of that. Both
// change alike with the units of the row and of the column, so the decision is
// the same in any units. Roundoff in the user's own numbers, such as
// cos(pi / 2), has no terms to compare with, so entries below 1e-15 of the
// largest size in their row are zero as well.
struct SizedRows {
  MatrixMap value;
  MatrixMap size;
};

// Sets entries that count as zero to zero. Then resets sizes to those of the
// values, except that at most 1e-4 of the old ones is kept: roundoff in an
// entry is relative to its terms, but sums of magnitudes grow over a long
// horizon where the entries themselves do not. `work` has room for a number per
// row.
void DropRoundoff(SizedRows m, double tolerance, double* work);

// For each of the first `count` columns, its largest entry relative to the
// largest one in the same row, or 1 if there is none.
void RelativeColumnSizes(const ConstMatrixMap& size, Index count,
                         double* column_size);

// Gauss-Jordan elimination with pivoting over the first `num_pivots`
// columns of `m`. Stops when every candidate counts as zero, and returns the
// rank r. Step i first swaps columns i and swaps[i]. With those swaps applied
// to m_before, `transform` is set such that
//   transform * m_before = m_after = [ I  * ]
//                                    [ 0  * ],
// where the entries below I and to its right within the pivot columns count as
// zero but are not set to it. Prefers entries that are large compared with
// their row and with column_size, which has one entry per pivot column and is
// swapped along. Beyond the pivot columns, sizes are valid only in the rows
// after the first r. `work` has room for PivotWork() numbers.
Index PivotWork(Index rows, Index cols, Index num_pivots);
Index RankRevealingEliminate(SizedRows m, Index num_pivots, double tolerance,
                             MatrixMap transform, int* swaps,
                             double* column_size, double* work);

// The same for a square matrix that is known to be regular, up to exact zeros.
Index GaussJordan(MatrixMap m, MatrixMap transform, int* swaps);

// Chooses rows of `m` that are linearly independent, and destroys it. Writes
// their indices to `selected`, which has room for the rows, and returns how
// many there are. `column_size` is work space, one entry per column, and `work`
// has room for PivotWork(rows, cols, cols).
Index SelectIndependentRows(SizedRows m, double tolerance, int* selected,
                            double* column_size, double* work);

// P K P' = L D L' of a symmetric indefinite matrix, with 1x1 and 2x2 pivots
// (Bunch-Kaufman). Reads both triangles and overwrites them.
struct IndefiniteFactor {
  Index n = 0;
  double* l = nullptr;          // n x n, unit lower.
  double* d_inverse = nullptr;  // n x 2: diagonal, then the entry below it.
  int* order = nullptr;
  double* work = nullptr;  // 3 n.
};
// `factor` keeps the pointers: d_inverse has room for 2 n, work for 3 n. Counts
// the signs of the eigenvalues; those that are zero are in neither count.
void FactorIndefinite(MatrixMap k, double* d_inverse, int* order, double* work,
                      IndefiniteFactor* factor, Index* positive,
                      Index* negative);
// x = K^-1 x.
void SolveIndefinite(const IndefiniteFactor& factor, MatrixMap x);

}  // namespace talweg::riccati
