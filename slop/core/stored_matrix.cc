#include "slop/core/stored_matrix.h"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <utility>

namespace slop {
namespace {

using Entries = std::vector<std::pair<Index, Index>>;

// Entry i of `entries` is stored at position i.
std::shared_ptr<const SparseIndex> MakeIndex(Index rows, Index cols,
                                             const Entries& entries) {
  auto index = std::make_shared<SparseIndex>();
  index->rows = rows;
  index->cols = cols;
  // Sorts by column, then row, then position in `entries`. Two stable counting
  // sorts, by row and then by column, are much faster than comparing.
  const auto sort_by = [](Index num_keys, const std::vector<Index>& from,
                          const auto& key) {
    std::vector<Index> start(num_keys + 1, 0);
    for (Index i : from) ++start[key(i) + 1];
    std::partial_sum(start.begin(), start.end(), start.begin());
    std::vector<Index> to(from.size());
    for (Index i : from) to[start[key(i)]++] = i;
    return to;
  };
  std::vector<Index> order(entries.size());
  std::iota(order.begin(), order.end(), Index{0});
  order = sort_by(rows, order, [&](Index i) { return entries[i].first; });
  order = sort_by(cols, order, [&](Index i) { return entries[i].second; });
  index->col_start.assign(cols + 1, 0);
  index->row.reserve(entries.size());
  for (Index i : order) {
    const auto& [row, col] = entries[i];
    eigen_assert(row >= 0 && row < rows && col >= 0 && col < cols);
    index->row.push_back(row);
    ++index->col_start[col + 1];
  }
  std::partial_sum(index->col_start.begin(), index->col_start.end(),
                   index->col_start.begin());
  index->position = std::move(order);
  return index;
}

// Step coordinate of column `j` of a stage block.
Index StageColumn(const OcpOffsets& ocp, const StageOffsets& s, Index j) {
  const Index n = s.nx + s.nu;
  return j < n ? s.x + j : ocp.parameters + j - n;
}

}  // namespace

Index SparseIndex::Find(Index target_row, Index col) const {
  const auto begin = row.begin() + col_start[col];
  const auto end = row.begin() + col_start[col + 1];
  const auto it = std::lower_bound(begin, end, target_row);
  if (it == end || *it != target_row) return -1;
  return position[it - row.begin()];
}

StoredMatrix StoredMatrix::Dense(Index rows, Index cols, bool symmetric) {
  StoredMatrix m;
  m.rows_ = rows;
  m.cols_ = cols;
  m.symmetric_ = symmetric;
  m.values_ = Eigen::VectorXd::Zero(rows * cols);
  return m;
}

StoredMatrix StoredMatrix::Sparse(Index rows, Index cols,
                                  const SparsityPattern& pattern,
                                  bool symmetric) {
  StoredMatrix m;
  m.rows_ = rows;
  m.cols_ = cols;
  m.symmetric_ = symmetric;
  m.values_ =
      Eigen::VectorXd::Zero(static_cast<Index>(pattern.nonzeros.size()));
  m.index_ = MakeIndex(rows, cols, pattern.nonzeros);
  return m;
}

StoredMatrix StoredMatrix::OcpJacobian(
    std::shared_ptr<const OcpOffsets> offsets) {
  StoredMatrix m;
  m.rows_ = offsets->num_rows;
  m.cols_ = offsets->num_steps;
  Index size = 0;
  const auto add = [&](Index rows, Index cols) {
    const Block block{size, rows, cols};
    size += rows * cols;
    return block;
  };
  const OcpOffsets& ocp = *offsets;
  if (!ocp.stages.empty()) {
    m.initial_ = add(ocp.num_initial_rows, ocp.stages[0].nx);
  }
  for (const StageOffsets& s : ocp.stages) {
    m.stage_.push_back(add(s.num_dynamics + s.num_constraints,
                           s.nx + s.nu + ocp.num_parameters));
    m.next_.push_back(add(s.num_dynamics, s.num_dynamics));
  }
  m.next_is_diagonal_.assign(m.next_.size(), 0);
  m.values_ = Eigen::VectorXd::Zero(size);
  m.offsets_ = std::move(offsets);
  m.ocp_index_ = std::make_shared<LazyIndex>();
  return m;
}

StoredMatrix StoredMatrix::OcpResidualJacobian(
    std::shared_ptr<const OcpOffsets> offsets) {
  StoredMatrix m;
  m.rows_ = offsets->num_residuals;
  m.cols_ = offsets->num_steps;
  Index size = 0;
  for (const StageOffsets& s : offsets->stages) {
    const Index cols = s.nx + s.nu + offsets->num_parameters;
    m.stage_.push_back({size, s.num_residuals, cols});
    size += s.num_residuals * cols;
  }
  m.values_ = Eigen::VectorXd::Zero(size);
  m.offsets_ = std::move(offsets);
  m.ocp_index_ = std::make_shared<LazyIndex>();
  return m;
}

StoredMatrix StoredMatrix::OcpHessian(
    std::shared_ptr<const OcpOffsets> offsets) {
  StoredMatrix m;
  m.rows_ = m.cols_ = offsets->num_steps;
  m.symmetric_ = true;
  Index size = 0;
  for (const StageOffsets& s : offsets->stages) {
    const Index n = s.nx + s.nu + offsets->num_parameters;
    m.stage_.push_back({size, n, n});
    size += n * n;
  }
  m.values_ = Eigen::VectorXd::Zero(size);
  m.offsets_ = std::move(offsets);
  m.ocp_index_ = std::make_shared<LazyIndex>();
  return m;
}

const SparseIndex& StoredMatrix::OcpIndex() const {
  std::call_once(ocp_index_->once, [this] {
    // Entries in the order of the values, without the upper triangles of a
    // Hessian's blocks.
    const OcpOffsets& ocp = *offsets_;
    Entries entries;
    std::vector<Index> positions;
    const auto add = [&](const Block& block, auto row_of, auto col_of) {
      for (Index j = 0; j < block.cols; ++j) {
        for (Index i = symmetric_ ? j : 0; i < block.rows; ++i) {
          entries.emplace_back(row_of(i), col_of(j));
          positions.push_back(block.offset + i + j * block.rows);
        }
      }
    };
    const auto identity = [](Index i) { return i; };
    add(initial_, identity, identity);
    for (size_t k = 0; k < stage_.size(); ++k) {
      const StageOffsets& s = ocp.stages[k];
      const auto column = [&](Index j) { return StageColumn(ocp, s, j); };
      if (symmetric_) {
        add(stage_[k], column, column);
        continue;
      }
      const Index first = next_.empty() ? s.residuals : s.dynamics;
      const auto row = [&](Index i) { return first + i; };
      add(stage_[k], row, column);
      if (next_.empty() || next_[k].cols == 0) continue;
      add(next_[k], row, [&](Index j) { return ocp.stages[k + 1].x + j; });
    }
    auto index =
        std::make_shared<SparseIndex>(*MakeIndex(rows_, cols_, entries));
    for (Index& position : index->position) position = positions[position];
    ocp_index_->index = std::move(index);
  });
  return *ocp_index_->index;
}

MatrixRef StoredMatrix::ref() {
  ForgetDiagonals();
  if (is_dense()) return MatrixRef(values_.data(), rows_, cols_, rows_);
  return MatrixRef(values_.data(), values_.size(), &index());
}

StoredMatrix::ConstDenseMap StoredMatrix::dense() const {
  eigen_assert(is_dense());
  return View({0, rows_, cols_});
}

StoredMatrix::DenseMap StoredMatrix::dense() {
  eigen_assert(is_dense());
  return View({0, rows_, cols_});
}

// Products with the blocks of an OCP layout. They are much faster than going
// through the index, which matters because every refinement step of a linear
// solve needs them.
namespace {

// Stage blocks are small, and Eigen's products have a setup cost that pays off
// for large ones. These are faster up to about 30 columns, and as fast beyond.

double Dot(const double* a, const double* b, Index size) {
  if (size >= 8) {
    return Eigen::Map<const Eigen::VectorXd>(a, size).dot(
        Eigen::Map<const Eigen::VectorXd>(b, size));
  }
  double sum = 0.0;
  for (Index i = 0; i < size; ++i) sum += a[i] * b[i];
  return sum;
}

// y += scale * a * x
// These take four columns at a time, which saves loads and stores of y, and
// keeps the sums of dot products apart.
template <typename Block>
void AddProduct(double scale, const Block& a, const double* x, double* y) {
  const Index rows = a.rows();
  const Index stride = a.outerStride();
  Index j = 0;
  for (; j + 4 <= a.cols(); j += 4) {
    const double* c = a.data() + j * stride;
    const double x0 = scale * x[j];
    const double x1 = scale * x[j + 1];
    const double x2 = scale * x[j + 2];
    const double x3 = scale * x[j + 3];
    for (Index i = 0; i < rows; ++i) {
      y[i] += x0 * c[i] + x1 * c[i + stride] + x2 * c[i + 2 * stride] +
              x3 * c[i + 3 * stride];
    }
  }
  for (; j < a.cols(); ++j) {
    const double* c = a.data() + j * stride;
    const double x_j = scale * x[j];
    for (Index i = 0; i < rows; ++i) y[i] += x_j * c[i];
  }
}

template <typename Block>
void AddTransposeProduct(double scale, const Block& a, const double* x,
                         double* y) {
  const Index rows = a.rows();
  const Index stride = a.outerStride();
  Index j = 0;
  for (; j + 4 <= a.cols(); j += 4) {
    const double* c = a.data() + j * stride;
    double sum[4] = {};
    for (Index i = 0; i < rows; ++i) {
      for (Index k = 0; k < 4; ++k) sum[k] += c[i + k * stride] * x[i];
    }
    for (Index k = 0; k < 4; ++k) y[j + k] += scale * sum[k];
  }
  for (; j < a.cols(); ++j) y[j] += scale * Dot(a.data() + j * stride, x, rows);
}

using Packet = Eigen::internal::packet_traits<double>::type;
constexpr Index kWidth = Eigen::internal::unpacket_traits<Packet>::size;
// Columns at a time, so that sums, factors and temporaries fit the registers:
// 32, except on x86 before AVX-512.
#if defined(EIGEN_VECTORIZE_SSE2) && !defined(EIGEN_VECTORIZE_AVX512)
constexpr Index kColumns = 4;
#else
constexpr Index kColumns = 8;
#endif

// rows += a * x and cols += scale * a' * y, for kCols columns of a.
template <Index kCols>
EIGEN_ALWAYS_INLINE void AddBothColumns(double scale, const double* a,
                                        Index stride, Index size,
                                        const double* x, const double* y,
                                        double* rows, double* cols) {
  using namespace Eigen::internal;  // NOLINT: packet operations.
  Packet factor[kCols];
  Packet sum[kCols];
  double last[kCols] = {};
  for (Index k = 0; k < kCols; ++k) {
    factor[k] = pset1<Packet>(x[k]);
    sum[k] = pset1<Packet>(0.0);
  }
  Index i = 0;
  for (; i + kWidth <= size; i += kWidth) {
    const Packet y_i = ploadu<Packet>(y + i);
    Packet row = ploadu<Packet>(rows + i);
    for (Index k = 0; k < kCols; ++k) {
      const Packet value = ploadu<Packet>(a + k * stride + i);
      row = pmadd(value, factor[k], row);
      sum[k] = pmadd(value, y_i, sum[k]);
    }
    pstoreu(rows + i, row);
  }
  for (; i < size; ++i) {
    double add = 0.0;
    for (Index k = 0; k < kCols; ++k) {
      const double value = a[k * stride + i];
      add += value * x[k];
      last[k] += value * y[i];
    }
    rows[i] += add;
  }
  for (Index k = 0; k < kCols; ++k) {
    cols[k] += scale * (predux(sum[k]) + last[k]);
  }
}

// rows += a * x and cols += scale * a' * y. The results overlap nothing.
void AddBothProducts(double scale, const double* a, Index stride, Index size,
                     Index num_cols, const double* x, const double* y,
                     double* rows, double* cols) {
  Index j = 0;
  for (; j + kColumns <= num_cols; j += kColumns) {
    AddBothColumns<kColumns>(scale, a + j * stride, stride, size, x + j, y,
                             rows, cols + j);
  }
  if constexpr (kColumns > 4) {
    if (j + 4 <= num_cols) {
      AddBothColumns<4>(scale, a + j * stride, stride, size, x + j, y, rows,
                        cols + j);
      j += 4;
    }
  }
  for (; j < num_cols; ++j) {
    AddBothColumns<1>(scale, a + j * stride, stride, size, x + j, y, rows,
                      cols + j);
  }
}

// Reads the lower triangle.
template <typename Block>
void AddSymmetricProduct(double scale, const Block& a, const double* x,
                         double* y) {
  constexpr Index kBlock = 4;
  const Index n = a.rows();
  const Index stride = a.outerStride();
  for (Index j = 0; j < n; j += kBlock) {
    const Index cols = std::min(kBlock, n - j);
    const double* c = a.data() + j * stride;
    double factor[kBlock];
    for (Index k = 0; k < cols; ++k) factor[k] = scale * x[j + k];
    for (Index k = 0; k < cols; ++k) {
      double sum = c[j + k + k * stride] * factor[k];
      for (Index i = k + 1; i < cols; ++i) {
        const double value = c[j + i + k * stride];
        y[j + i] += value * factor[k];
        sum += value * factor[i];
      }
      y[j + k] += sum;
    }
    // Only full blocks have something below them.
    const Index first = j + cols;
    if (first < n) {
      AddBothColumns<kBlock>(scale, c + first, stride, n - first, factor,
                             x + first, y + first, y + j);
    }
  }
}

}  // namespace

template <bool kTranspose>
void StoredMatrix::ApplyBlocks(double scale, const ConstVectorRef& x,
                               VectorRef y) const {
  const OcpOffsets& ocp = *offsets_;
  const Index np = ocp.num_parameters;
  const auto add = [&](const auto& block, Index row, Index col) {
    if (block.size() == 0) return;
    if constexpr (kTranspose) {
      AddTransposeProduct(scale, block, x.data() + row, y.data() + col);
    } else {
      AddProduct(scale, block, x.data() + col, y.data() + row);
    }
  };
  const bool is_jacobian = !next_.empty();
  if (is_jacobian && !ocp.stages.empty()) add(initial(), 0, 0);
  for (size_t k = 0; k < ocp.stages.size(); ++k) {
    const StageOffsets& s = ocp.stages[k];
    const ConstDenseMap block = stage(k);
    const Index n = s.nx + s.nu;
    if (symmetric_) {
      const double* x_k = x.data() + s.x;
      const double* p = x.data() + ocp.parameters;
      double* y_k = y.data() + s.x;
      double* y_p = y.data() + ocp.parameters;
      AddSymmetricProduct(scale, block.topLeftCorner(n, n), x_k, y_k);
      if (np > 0) {
        const auto coupling = block.bottomLeftCorner(np, n);
        AddProduct(scale, coupling, x_k, y_p);
        AddTransposeProduct(scale, coupling, p, y_k);
        AddSymmetricProduct(scale, block.bottomRightCorner(np, np), p, y_p);
      }
      continue;
    }
    const Index row = is_jacobian ? s.dynamics : s.residuals;
    add(block.leftCols(n), row, s.x);
    add(block.rightCols(np), row, ocp.parameters);
    if (!is_jacobian || s.num_dynamics == 0) continue;
    const Index next = ocp.stages[k + 1].x;
    if (next_is_diagonal(k)) {
      const double* from = x.data() + (kTranspose ? row : next);
      double* to = y.data() + (kTranspose ? next : row);
      const double* diagonal = next_state(k).data();
      for (Index i = 0; i < s.num_dynamics; ++i) {
        to[i] += scale * diagonal[i * (s.num_dynamics + 1)] * from[i];
      }
    } else {
      add(next_state(k), row, next);
    }
  }
}

void StoredMatrix::ApplyBoth(const ConstVectorRef& x, const ConstVectorRef& y,
                             VectorRef rows, VectorRef cols) const {
  if (!is_ocp() || next_.empty()) {
    MultiplyAdd(1.0, x, rows);
    TransposeMultiplyAdd(-1.0, y, cols);
    return;
  }
  const OcpOffsets& ocp = *offsets_;
  const auto add = [&](const ConstDenseMap& block, Index first_col, Index count,
                       Index row, Index col) {
    if (block.rows() == 0 || count == 0) return;
    AddBothProducts(-1.0, block.data() + first_col * block.outerStride(),
                    block.outerStride(), block.rows(), count, x.data() + col,
                    y.data() + row, rows.data() + row, cols.data() + col);
  };
  if (!ocp.stages.empty()) add(initial(), 0, initial_.cols, 0, 0);
  for (Index k = 0; k < static_cast<Index>(ocp.stages.size()); ++k) {
    const StageOffsets& s = ocp.stages[k];
    const Index n = s.nx + s.nu;
    add(stage(k), 0, n, s.dynamics, s.x);
    add(stage(k), n, ocp.num_parameters, s.dynamics, ocp.parameters);
    if (s.num_dynamics == 0) continue;
    const Index next = ocp.stages[k + 1].x;
    if (!next_is_diagonal(k)) {
      add(next_state(k), 0, s.num_dynamics, s.dynamics, next);
      continue;
    }
    const double* diagonal = next_state(k).data();
    for (Index i = 0; i < s.num_dynamics; ++i) {
      const double value = diagonal[i * (s.num_dynamics + 1)];
      rows[s.dynamics + i] += value * x[next + i];
      cols[next + i] -= value * y[s.dynamics + i];
    }
  }
}

template <bool kTranspose>
void StoredMatrix::Apply(double scale, const ConstVectorRef& x,
                         VectorRef y) const {
  if (is_dense()) {
    if (rows_ == 0 || cols_ == 0) return;
    if (symmetric_) {
      y.noalias() += (scale * dense()).selfadjointView<Eigen::Lower>() * x;
    } else if constexpr (kTranspose) {
      y.noalias() += scale * (dense().transpose() * x);
    } else {
      y.noalias() += scale * (dense() * x);
    }
    return;
  }
  if (is_ocp()) {
    ApplyBlocks<kTranspose>(scale, x, y);
    return;
  }
  const SparseIndex& index = this->index();
  for (Index j = 0; j < cols_; ++j) {
    const double x_j = kTranspose && !symmetric_ ? 0.0 : scale * x[j];
    double dot = 0.0;
    for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
      const Index i = index.row[p];
      const double value = values_[index.position[p]];
      if (symmetric_) {
        y[i] += value * x_j;
        if (i != j) dot += value * x[i];
      } else if constexpr (kTranspose) {
        dot += value * x[i];
      } else {
        y[i] += value * x_j;
      }
    }
    if (symmetric_ || kTranspose) y[j] += scale * dot;
  }
}

void StoredMatrix::MultiplyAdd(double scale, const ConstVectorRef& x,
                               VectorRef y) const {
  Apply<false>(scale, x, y);
}

void StoredMatrix::TransposeMultiplyAdd(double scale, const ConstVectorRef& x,
                                        VectorRef y) const {
  Apply<true>(scale, x, y);
}

Eigen::MatrixXd StoredMatrix::ToDense() const {
  Eigen::MatrixXd result = Eigen::MatrixXd::Zero(rows_, cols_);
  if (is_dense()) {
    result = dense();
  } else {
    for (Index j = 0; j < cols_; ++j) {
      for (Index p = index().col_start[j]; p < index().col_start[j + 1]; ++p) {
        result(index().row[p], j) += values_[index().position[p]];
      }
    }
  }
  if (symmetric_) {
    result.triangularView<Eigen::StrictlyUpper>() =
        result.transpose().triangularView<Eigen::StrictlyUpper>();
  }
  return result;
}

}  // namespace slop
