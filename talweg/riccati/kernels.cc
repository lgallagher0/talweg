#include "talweg/riccati/kernels.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

#include "talweg/riccati/tiles.h"

namespace talweg::riccati {

namespace {

using tiles::kTileRows;

#ifdef __APPLE__
// Multiply-adds from which Accelerate is faster. Measured on an M4.
constexpr Index kLargeProduct = 16000;
#endif

// Calls strip(first row, rows, first of the depth, depth, a', stride) for all
// of a', in pieces that fit a small buffer.
template <typename Function>
void ForTransposedStrips(const ConstMatrixMap& a, const Function& strip) {
  constexpr Index kDepth = 128;
  double packed[kTileRows * kDepth];
  for (Index k = 0; k < a.rows(); k += kDepth) {
    const Index depth = std::min(kDepth, a.rows() - k);
    for (Index i = 0; i < a.cols(); i += kTileRows) {
      const Index rows = std::min(kTileRows, a.cols() - i);
      for (Index r = 0; r < rows; ++r) {
        const double* column = a.data() + (i + r) * a.outerStride() + k;
        for (Index d = 0; d < depth; ++d) packed[d * kTileRows + r] = column[d];
      }
      strip(i, rows, k, depth, packed, kTileRows);
    }
  }
}

// Lists the nonzeros of a vector, NaN included, and returns how many there are.
// Both arrays need room for all entries.
Index FindNonzeros(const double* x, Index size, int* index, double* value) {
  Index count = 0;
  Index i = 0;
  const auto add_up_to = [&](Index end) {
    for (; i < end; ++i) {
      index[count] = static_cast<int>(i);
      value[count] = x[i];
      count += x[i] != 0.0;  // True for NaN.
    }
  };
  // Most groups of four are zero.
  while (i + 4 <= size) {
    const auto bits = [&](Index e) {
      return std::bit_cast<uint64_t>(x[i + e]);
    };
    const uint64_t any = bits(0) | bits(1) | bits(2) | bits(3);
    if (any << 1 == 0) {  // Apart from the signs.
      i += 4;
    } else {
      add_up_to(i + 4);
    }
  }
  add_up_to(size);
  return count;
}

}  // namespace

void MultiplyAdd(double scale, const ConstMatrixMap& a, const ConstMatrixMap& b,
                 MatrixMap c) {
#ifdef __APPLE__
  // Apple's matrix unit has a cost to start, and is several times faster than
  // the tiles from there on.
  if (c.size() * a.cols() >= kLargeProduct) {
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, c.rows(), c.cols(),
                a.cols(), scale, a.data(), a.outerStride(), b.data(),
                b.outerStride(), 1.0, c.data(), c.outerStride());
    return;
  }
#endif
  tiles::Product(scale, c.rows(), c.cols(), a.cols(), a.data(), a.outerStride(),
                 {b.data(), 1, b.outerStride()}, c.data(), c.outerStride());
}

void MultiplyTransposedAddLower(double scale, const ConstMatrixMap& a,
                                const ConstMatrixMap& b, MatrixMap c,
                                double* work) {
#ifdef __APPLE__
  const Index n = c.rows();
  if (n * n * a.cols() >= kLargeProduct) {
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, n, n, a.cols(), scale,
                a.data(), a.outerStride(), b.data(), b.outerStride(), 0.0, work,
                n);
    for (Index j = 0; j < n; ++j) {
      c.col(j).tail(n - j) += ConstVectorMap(work + j * n + j, n - j);
    }
    return;
  }
#else
  (void)work;
#endif
  tiles::ProductLower(scale, c.rows(), a.cols(), a.data(), a.outerStride(),
                      {b.data(), b.outerStride(), 1}, c.data(),
                      c.outerStride());
}

void TransposeMultiplyAdd(double scale, const ConstMatrixMap& a,
                          const ConstMatrixMap& b, MatrixMap c) {
  ForTransposedStrips(a, [&](Index i, Index rows, Index k, Index depth,
                             const double* packed, Index stride) {
    tiles::Strip(scale, rows, c.cols(), depth, packed, stride,
                 {b.data() + k, 1, b.outerStride()}, c.data() + i,
                 c.outerStride());
  });
}

void TransposeMultiplyAddLower(double scale, const ConstMatrixMap& a,
                               const ConstMatrixMap& b, MatrixMap c) {
  ForTransposedStrips(a, [&](Index i, Index rows, Index k, Index depth,
                             const double* packed, Index stride) {
    tiles::StripLower(scale, i, rows, depth, packed, stride,
                      {b.data() + k, 1, b.outerStride()}, c.data() + i,
                      c.outerStride());
  });
}

void SymmetricUpdate(double scale, const ConstMatrixMap& a, MatrixMap c) {
  tiles::ProductLower(scale, c.rows(), a.cols(), a.data(), a.outerStride(),
                      {a.data(), a.outerStride(), 1}, c.data(),
                      c.outerStride());
}

void Apply(double scale, const ConstMatrixMap& a, const double* x, double* y) {
  tiles::Apply(scale, a.rows(), a.cols(), a.data(), a.outerStride(), x, y);
}

void ApplyTransposed(double scale, const ConstMatrixMap& a, const double* x,
                     double* y) {
  tiles::ApplyTransposed(scale, a.rows(), a.cols(), a.data(), a.outerStride(),
                         x, y);
}

void Mirror(MatrixMap m) {
  for (Index j = 0; j < m.cols(); ++j) {
    for (Index i = j + 1; i < m.rows(); ++i) m(j, i) = m(i, j);
  }
}

bool FindSparseColumns(const ConstMatrixMap& a, Index first, Index count,
                       SparseColumns* s) {
  // Dense products need about as long as sparse ones for a sixth of the
  // entries, and small ones are not worth the search.
  constexpr Index kMinRows = 12;
  if (a.rows() < kMinRows) return false;
  const Index limit = a.size() / 6;
  Index nonzeros = 0;
  s->cols = a.cols();
  for (Index j = 0; j < a.cols(); ++j) {
    s->start[j] = static_cast<int>(nonzeros);
    const Index from = j < count           ? first + j
                       : j < first + count ? j - count
                                           : j;
    nonzeros += FindNonzeros(a.data() + from * a.outerStride(), a.rows(),
                             s->row + nonzeros, s->value + nonzeros);
    if (nonzeros > limit) return false;
  }
  s->start[a.cols()] = static_cast<int>(nonzeros);
  return true;
}

void MultiplyAdd(const ConstMatrixMap& a, const SparseColumns& s, MatrixMap c) {
  for (Index j = 0; j < s.cols; ++j) {
    const int first = s.start[j];
    tiles::AddColumns(c.rows(), s.start[j + 1] - first, s.row + first,
                      s.value + first, a.data(), a.outerStride(),
                      c.data() + j * c.outerStride());
  }
}

void TransposeMultiplyAddLower(const SparseColumns& s,
                               const ConstMatrixMap& b_transposed,
                               MatrixMap c) {
  for (Index j = 0; j < s.cols; ++j) {
    const int first = s.start[j];
    tiles::AddColumns(c.rows() - j, s.start[j + 1] - first, s.row + first,
                      s.value + first, b_transposed.data() + j,
                      b_transposed.outerStride(),
                      c.data() + j + j * c.outerStride());
  }
}

void SubtractBothProducts(const ConstMatrixMap& a, const ConstMatrixMap& b,
                          MatrixMap c) {
  const Index n = c.rows();
  if (n == 0 || a.cols() == 0) return;
#ifdef __APPLE__
  if (n * n * a.cols() >= kLargeProduct) {
    cblas_dsyr2k(CblasColMajor, CblasLower, CblasNoTrans, n, a.cols(), -1.0,
                 a.data(), a.outerStride(), b.data(), b.outerStride(), 1.0,
                 c.data(), c.outerStride());
    return;
  }
#endif
  tiles::ProductLower(-1.0, n, a.cols(), a.data(), a.outerStride(),
                      {b.data(), b.outerStride(), 1}, c.data(),
                      c.outerStride());
  tiles::ProductLower(-1.0, n, a.cols(), b.data(), b.outerStride(),
                      {a.data(), a.outerStride(), 1}, c.data(),
                      c.outerStride());
}

PivotStatus PanelCholesky(MatrixMap m, const double* scale, double tolerance,
                          double* smallest) {
  return tiles::FactorPanel(m.rows(), m.cols(), m.data(), m.outerStride(),
                            scale, tolerance, smallest);
}

void SolveLower(const ConstMatrixMap& l, MatrixMap x) {
  const Index n = l.cols();
  for (Index c = 0; c < x.cols(); ++c) {
    for (Index j = 0; j < n; ++j) {
      const double v = x(j, c) /= l(j, j);
      for (Index i = j + 1; i < n; ++i) x(i, c) -= v * l(i, j);
    }
  }
}

void SolveLowerTransposed(const ConstMatrixMap& l, MatrixMap x) {
  const Index n = l.cols();
  for (Index c = 0; c < x.cols(); ++c) {
    for (Index j = n - 1; j >= 0; --j) {
      double v = x(j, c);
      for (Index i = j + 1; i < n; ++i) v -= l(i, j) * x(i, c);
      x(j, c) = v / l(j, j);
    }
  }
}

namespace {

// Relative to the largest size in the row.
constexpr double kUserRoundoff = 1e-15;

struct Pivot {
  Index row = -1;
  Index col = -1;
};

// A pivot this large compared with its row and column is taken without a search
// through all candidates.
constexpr double kGoodPivot = 0.1;

// The state of an elimination. Columns from `num_active` on count towards the
// sizes of the rows, but it leaves them alone.
class Pivoting {
 public:
  // `work` has room for 5 numbers per row.
  Pivoting(const SizedRows& m, Index num_active, double tolerance, double* work)
      : value_(m.value),
        size_(m.size),
        rows_(m.value.rows()),
        num_active_(num_active),
        tolerance_(tolerance),
        largest_(work, rows_),
        factor_(work + rows_, rows_),
        factor_size_(work + 2 * rows_, rows_),
        score_(work + 3 * rows_, rows_),
        largest_passive_(work + 4 * rows_, rows_) {
    largest_passive_.setZero();
    for (Index j = num_active_; j < size_.cols(); ++j) {
      largest_passive_ = largest_passive_.cwiseMax(size_.col(j));
    }
    largest_.setZero();
    for (Index j = 0; j < num_active_; ++j) {
      largest_ = largest_.cwiseMax(size_.col(j));
    }
  }

  // Moves rows whose active entries are all exactly zero behind the others and
  // leaves them out from then on: no step changes them. Rows that involve only
  // states are common, and each search would go through them. Calls
  // swap(a, b) for each two rows that it swaps. Returns how many are left.
  // Comes before everything else. The others keep their order, and so do the
  // zero rows if there are no others: of rows that contradict each other, the
  // order decides which one is dropped.
  template <typename Swap>
  Index SetAsideZeroRows(const Swap& swap) {
    Index active = 0;
    for (Index i = 0; i < rows_; ++i) {
      if (largest_[i] == 0.0) continue;
      if (i != active) {
        SwapRows(i, active);
        swap(i, active);
      }
      ++active;
    }
    rows_ = active;
    largest_ = largest_.cwiseMax(largest_passive_);
    return rows_;
  }

  // Among rows from `first` on and columns [first, end). The best one is
  // largest relative to its row and column. Only a search through all of them
  // can say that there is none.
  Pivot Find(Index first, Index end, const double* column_size) {
    const Index rows = rows_ - first;
    double* inverse = factor_.data();  // Free between two pivots.
    double* score = score_.data();
    const double* largest = largest_.data() + first;
    for (Index i = 0; i < rows; ++i) {
      inverse[i] = largest[i] > 0.0 ? 1.0 / largest[i] : 0.0;
    }
    Pivot pivot = FindGood(first, end, column_size);
    if (pivot.row >= 0) return pivot;
    double best = 0.0;
    for (Index j = first; j < end; ++j) {
      const double* value = value_.data() + j * value_.outerStride() + first;
      const double* size = size_.data() + j * size_.outerStride() + first;
      for (Index i = 0; i < rows; ++i) {
        const double v = std::abs(value[i]);
        const bool counts =
            (v > tolerance_ * size[i]) & (v > kUserRoundoff * largest[i]);
        score[i] = counts ? v * inverse[i] : 0.0;
      }
      const double top = score_.head(rows).maxCoeff();
      if (!(top > best * column_size[j])) continue;
      best = top / column_size[j];
      Index i;
      score_.head(rows).maxCoeff(&i);
      pivot = {first + i, j};
    }
    return pivot;
  }

  void SwapRows(Index a, Index b) {
    auto values = value_.leftCols(num_active_);
    auto sizes = size_.leftCols(num_active_);
    values.row(a).swap(values.row(b));
    sizes.row(a).swap(sizes.row(b));
    std::swap(largest_[a], largest_[b]);
    std::swap(largest_passive_[a], largest_passive_[b]);
  }

  void ScaleRow(Index r, double scale) {
    value_.row(r).head(num_active_) *= scale;
    size_.row(r).head(num_active_) *= std::abs(scale);
    largest_passive_[r] *= std::abs(scale);
  }

  // Subtracts row r, times the entries of column r, from the rows after it, or
  // from all others if `all`. Leaves column r alone.
  void Subtract(Index r, bool all) {
    const Index first = all ? 0 : r + 1;
    const Index rows = rows_ - first;
    double* factor = factor_.data() + first;
    double* factor_size = factor_size_.data() + first;
    double* largest = largest_.data() + first;
    // Zero in the rows that are set aside.
    factor_ = value_.col(r);
    factor_size_ = size_.col(r);
    factor_[r] = factor_size_[r] = 0.0;
    // An upper bound, since the columns are not at hand.
    largest_passive_ += largest_passive_[r] * factor_.cwiseAbs();
    largest_ = largest_passive_;
    for (Index j = r + 1; j < num_active_; ++j) {
      double* value = value_.data() + j * value_.outerStride() + first;
      double* size = size_.data() + j * size_.outerStride() + first;
      const double v = value_(r, j);
      const double v_abs = std::abs(v);
      const double v_size = size_(r, j);
      if (v_size == 0.0) {
        for (Index i = 0; i < rows; ++i) {
          largest[i] = largest[i] > size[i] ? largest[i] : size[i];
        }
        continue;
      }
      for (Index i = 0; i < rows; ++i) {
        value[i] -= v * factor[i];
        const double s =
            size[i] + v_size * std::abs(factor[i]) + v_abs * factor_size[i];
        size[i] = s;
        largest[i] = largest[i] > s ? largest[i] : s;
      }
    }
  }
  // Column r before the last Subtract, with a zero in row r.
  const VectorMap& factor() const { return factor_; }
  const VectorMap& factor_size() const { return factor_size_; }

 private:
  // Goes back and forth between the best entry of a row and that of a column.
  // Expects the inverse sizes of the rows in factor_.
  Pivot FindGood(Index first, Index end, const double* column_size) const {
    const auto score = [&](Index i, Index j) {
      const double v = std::abs(value_(i, j));
      if (v <= tolerance_ * size_(i, j) || v <= kUserRoundoff * largest_[i]) {
        return 0.0;
      }
      return v * factor_[i - first] / column_size[j];
    };
    Pivot pivot{first, -1};
    double best = 0.0;
    for (int pass = 0; pass < 3; ++pass) {
      const Pivot before = pivot;
      for (Index j = first; j < end; ++j) {
        const double s = score(pivot.row, j);
        if (s > best) best = s, pivot.col = j;
      }
      if (pivot.col < 0) return {};
      for (Index i = first; i < rows_; ++i) {
        const double s = score(i, pivot.col);
        if (s > best) best = s, pivot.row = i;
      }
      if (pivot.row == before.row) break;
    }
    return best >= kGoodPivot ? pivot : Pivot{};
  }

  MatrixMap value_;
  MatrixMap size_;
  Index rows_;
  Index num_active_;
  double tolerance_;
  VectorMap largest_;  // Size in each row that is not done.
  VectorMap factor_;
  VectorMap factor_size_;
  VectorMap score_;
  VectorMap largest_passive_;
};

}  // namespace

void DropRoundoff(SizedRows m, double tolerance, double* work) {
  constexpr double kKept = 1e-4;
  const Index rows = m.value.rows();
  VectorMap largest(work, rows);
  largest.setZero();
  for (Index j = 0; j < m.size.cols(); ++j) {
    largest = largest.cwiseMax(m.size.col(j));
  }
  for (Index j = 0; j < m.value.cols(); ++j) {
    double* value = m.value.data() + j * m.value.outerStride();
    double* size = m.size.data() + j * m.size.outerStride();
    for (Index i = 0; i < rows; ++i) {
      const double v = std::abs(value[i]);
      const bool is_zero =
          (v <= tolerance * size[i]) | (v <= kUserRoundoff * work[i]);
      const double kept = std::max(v, kKept * size[i]);
      value[i] = is_zero ? 0.0 : value[i];
      size[i] = is_zero ? 0.0 : kept;
    }
  }
}

void RelativeColumnSizes(const ConstMatrixMap& size, Index count,
                         double* column_size) {
  for (Index j = 0; j < count; ++j) column_size[j] = 0.0;
  for (Index i = 0; i < size.rows(); ++i) {
    const double largest = size.cols() == 0 ? 0.0 : size.row(i).maxCoeff();
    if (largest == 0.0) continue;
    for (Index j = 0; j < count; ++j) {
      column_size[j] = std::max(column_size[j], size(i, j) / largest);
    }
  }
  for (Index j = 0; j < count; ++j) {
    if (column_size[j] == 0.0) column_size[j] = 1.0;
  }
}

Index PivotWork(Index rows, Index cols, Index num_pivots) {
  return rows * (5 + rows + (cols - num_pivots));
}

Index RankRevealingEliminate(SizedRows m, Index num_pivots, double tolerance,
                             MatrixMap transform, int* swaps,
                             double* column_size, double* work) {
  MatrixMap value = m.value;
  MatrixMap size = m.size;
  const Index rows = value.rows();
  const Index passive = value.cols() - num_pivots;
  Pivoting pivoting(m, num_pivots, tolerance, work);
  MatrixMap transform_size = Mat(work + 5 * rows, rows, rows);
  transform.setIdentity();
  const Index active = pivoting.SetAsideZeroRows(
      [&](Index a, Index b) { transform.row(a).swap(transform.row(b)); });
  if (passive > 0) transform_size = transform;
  const Index limit = std::min(active, num_pivots);
  Index rank = limit;
  for (Index r = 0; r < limit; ++r) {
    const auto [row, col] = pivoting.Find(r, num_pivots, column_size);
    if (row < 0) {
      rank = r;
      break;
    }
    if (row != r) {
      pivoting.SwapRows(row, r);
      transform.row(row).swap(transform.row(r));
      if (passive > 0) transform_size.row(row).swap(transform_size.row(r));
    }
    if (col != r) {
      value.col(col).swap(value.col(r));
      size.col(col).swap(size.col(r));
      std::swap(column_size[col], column_size[r]);
    }
    swaps[r] = static_cast<int>(col);
    const double inverse = 1.0 / value(r, r);
    pivoting.ScaleRow(r, inverse);
    transform.row(r) *= inverse;
    value(r, r) = 1.0;
    // Columns before r are done: they are zero in row r.
    pivoting.Subtract(r, true);
    for (Index j = 0; j < rows; ++j) {
      const double v = transform(r, j);
      if (v == 0.0) continue;
      transform.col(j).head(active) -= v * pivoting.factor().head(active);
      if (passive == 0) continue;
      const double v_size = transform_size(r, j) * std::abs(inverse);
      const Index after = active - r - 1;
      transform_size.col(j).segment(r + 1, after) +=
          v_size * pivoting.factor().segment(r + 1, after).cwiseAbs() +
          std::abs(v) * pivoting.factor_size().segment(r + 1, after);
    }
    for (Index i = 0; i < rows; ++i) {
      if (i != r) value(i, r) = size(i, r) = 0.0;
    }
  }
  if (passive > 0 && (rank > 0 || active < rows)) {
    // All steps at once for the other columns.
    MatrixMap before = Mat(work + 5 * rows + rows * rows, rows, passive);
    MatrixMap after = Block(value, 0, num_pivots, rows, passive);
    before = after;
    after.setZero();
    MultiplyAdd(1.0, transform, before, after);
    const Index left = rows - rank;
    if (left > 0) {
      MatrixMap size_after = Block(size, 0, num_pivots, rows, passive);
      before = size_after;
      size_after.bottomRows(left).setZero();
      MultiplyAdd(1.0, Block(transform_size, rank, 0, left, rows), before,
                  Block(size_after, rank, 0, left, passive));
    }
  }
  return rank;
}

Index GaussJordan(MatrixMap m, MatrixMap transform, int* swaps) {
  const Index n = m.rows();
  for (Index r = 0; r < n; ++r) {
    double best = 0.0;
    Index row = -1;
    Index col = -1;
    for (Index j = r; j < n; ++j) {
      for (Index i = r; i < n; ++i) {
        if (std::abs(m(i, j)) > best) {
          best = std::abs(m(i, j));
          row = i;
          col = j;
        }
      }
    }
    if (row < 0) return r;
    if (row != r) {
      m.row(row).swap(m.row(r));
      transform.row(row).swap(transform.row(r));
    }
    if (col != r) m.col(col).swap(m.col(r));
    swaps[r] = static_cast<int>(col);
    const double inverse = 1.0 / m(r, r);
    m.row(r) *= inverse;
    transform.row(r) *= inverse;
    for (Index i = 0; i < n; ++i) {
      const double v = m(i, r);
      if (i == r || v == 0.0) continue;
      m.row(i) -= v * m.row(r);
      transform.row(i) -= v * transform.row(r);
    }
  }
  return n;
}

Index SelectIndependentRows(SizedRows m, double tolerance, int* selected,
                            double* column_size, double* work) {
  MatrixMap value = m.value;
  MatrixMap size = m.size;
  const Index rows = value.rows();
  const Index cols = value.cols();
  for (Index i = 0; i < rows; ++i) selected[i] = static_cast<int>(i);
  RelativeColumnSizes(size, cols, column_size);
  Pivoting pivoting(m, cols, tolerance, work);
  const Index limit =
      std::min(cols, pivoting.SetAsideZeroRows([&](Index a, Index b) {
        std::swap(selected[a], selected[b]);
      }));
  for (Index r = 0; r < limit; ++r) {
    const auto [row, col] = pivoting.Find(r, cols, column_size);
    if (row < 0) return r;
    if (row != r) {
      pivoting.SwapRows(row, r);
      std::swap(selected[row], selected[r]);
    }
    if (col != r) {
      value.col(col).swap(value.col(r));
      size.col(col).swap(size.col(r));
      std::swap(column_size[col], column_size[r]);
    }
    const double inverse = 1.0 / value(r, r);
    for (Index i = r + 1; i < rows; ++i) {
      value(i, r) *= inverse;
      size(i, r) *= std::abs(inverse);
    }
    pivoting.Subtract(r, false);
    // Done, and no longer part of the rows' sizes.
    size.col(r).tail(rows - r - 1).setZero();
  }
  return limit;
}

void FactorIndefinite(MatrixMap k, double* d_inverse, int* order, double* work,
                      IndefiniteFactor* factor, Index* positive,
                      Index* negative) {
  // Above this ratio a 1x1 pivot limits the growth of the entries as well as a
  // 2x2 pivot does.
  const double alpha = (1.0 + std::sqrt(17.0)) / 8.0;
  constexpr double kZero = 1e-14;
  const Index n = k.rows();
  *factor = {n, k.data(), d_inverse, order, work};
  *positive = *negative = 0;
  double* size = work;  // Largest magnitude that each diagonal entry has had.
  double* first = work + n;
  double* second = work + 2 * n;
  for (Index i = 0; i < n; ++i) {
    order[i] = static_cast<int>(i);
    size[i] = std::abs(k(i, i));
    d_inverse[i] = d_inverse[n + i] = 0.0;
  }
  const auto swap = [&](Index a, Index b) {
    if (a == b) return;
    k.row(a).swap(k.row(b));
    k.col(a).swap(k.col(b));
    std::swap(order[a], order[b]);
    std::swap(size[a], size[b]);
  };
  Index j = 0;
  while (j < n) {
    const double diagonal = std::abs(k(j, j));
    double below = 0.0;
    Index row = j;
    for (Index i = j + 1; i < n; ++i) {
      if (std::abs(k(i, j)) > below) {
        below = std::abs(k(i, j));
        row = i;
      }
    }
    bool two = false;
    if (diagonal < alpha * below) {
      double other = 0.0;
      for (Index i = j; i < n; ++i) {
        if (i != row) other = std::max(other, std::abs(k(i, row)));
      }
      if (diagonal * other >= alpha * below * below) {
        // Keep j.
      } else if (std::abs(k(row, row)) >= alpha * other) {
        swap(j, row);
      } else {
        swap(j + 1, row);
        two = true;
      }
    }
    if (!two) {
      const double pivot = k(j, j);
      if (std::abs(pivot) <= kZero * size[j] || !std::isfinite(pivot)) {
        // Counted as neither sign. Its column is negligible too.
        for (Index i = j + 1; i < n; ++i) k(i, j) = 0.0;
        ++j;
        continue;
      }
      ++*(pivot > 0.0 ? positive : negative);
      const double inverse = 1.0 / pivot;
      d_inverse[j] = inverse;
      for (Index c = j + 1; c < n; ++c) {
        const double v = k(c, j) * inverse;
        if (v == 0.0) continue;
        for (Index i = j + 1; i < n; ++i) k(i, c) -= v * k(i, j);
        size[c] = std::max(size[c], std::abs(k(c, c)));
      }
      for (Index i = j + 1; i < n; ++i) k(i, j) *= inverse;
      ++j;
      continue;
    }
    // A chosen 2x2 pivot always has one eigenvalue of each sign.
    ++*positive;
    ++*negative;
    const double a = k(j, j);
    const double b = k(j + 1, j);
    const double c = k(j + 1, j + 1);
    // Divided by b first, which is the largest entry.
    const double det = (a / b) * (c / b) - 1.0;
    const double ia = c / b / b / det;
    const double ib = -1.0 / b / det;
    const double ic = a / b / b / det;
    d_inverse[j] = ia;
    d_inverse[n + j] = ib;
    d_inverse[j + 1] = ic;
    for (Index i = j + 2; i < n; ++i) {
      first[i] = k(i, j);
      second[i] = k(i, j + 1);
      k(i, j) = first[i] * ia + second[i] * ib;
      k(i, j + 1) = first[i] * ib + second[i] * ic;
    }
    for (Index col = j + 2; col < n; ++col) {
      const double p = k(col, j);
      const double q = k(col, j + 1);
      for (Index i = j + 2; i < n; ++i) {
        k(i, col) -= first[i] * p + second[i] * q;
      }
      size[col] = std::max(size[col], std::abs(k(col, col)));
    }
    k(j + 1, j) = 0.0;
    j += 2;
  }
}

void SolveIndefinite(const IndefiniteFactor& factor, MatrixMap x) {
  const Index n = factor.n;
  double* work = factor.work;
  const ConstMatrixMap l = Mat(static_cast<const double*>(factor.l), n, n);
  const double* diagonal = factor.d_inverse;
  const double* below = factor.d_inverse + n;
  for (Index c = 0; c < x.cols(); ++c) {
    for (Index i = 0; i < n; ++i) work[i] = x(factor.order[i], c);
    for (Index j = 0; j < n; ++j) {
      for (Index i = j + 1; i < n; ++i) work[i] -= l(i, j) * work[j];
    }
    double carry = 0.0;
    for (Index i = 0; i < n; ++i) {
      const double v = work[i];
      const double next = i + 1 < n ? work[i + 1] : 0.0;
      work[i] = carry + diagonal[i] * v + below[i] * next;
      carry = below[i] * v;
    }
    for (Index j = n - 1; j >= 0; --j) {
      for (Index i = j + 1; i < n; ++i) work[j] -= l(i, j) * work[i];
    }
    for (Index i = 0; i < n; ++i) x(factor.order[i], c) = work[i];
  }
}

}  // namespace talweg::riccati
