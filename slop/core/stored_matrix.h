#pragma once

#include <memory>
#include <mutex>
#include <vector>

#include "slop/core/layout.h"
#include "slop/core/matrix_ref.h"
#include "slop/core/types.h"

namespace slop {

// A Jacobian or Hessian. User code writes it through ref(), and linear solvers
// read the same memory. The structure never changes after construction.
//
//   layout   how to read it fast
//   dense    dense()
//   sparse   index() with values()
//   OCP      stage(k), next_state(k), initial(); or index() with values(), so a
//            sparse solver needs no special case for control problems
//
// Symmetric matrices store the lower triangle. Entries above the diagonal of a
// dense block are not meaningful and must not be read.
//
// Values start at zero and are never cleared, because user code only writes the
// entries that can be nonzero.
class StoredMatrix {
 public:
  using DenseMap = MatrixRef::DenseMap;
  using ConstDenseMap =
      Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>>;

  StoredMatrix() = default;  // 0 x 0, dense.

  static StoredMatrix Dense(Index rows, Index cols, bool symmetric = false);
  static StoredMatrix Sparse(Index rows, Index cols,
                             const SparsityPattern& pattern,
                             bool symmetric = false);

  // OCP matrices are a set of dense blocks, one after the other. With
  // n_k = nx + nu and p parameters, stage k has
  //
  //   Jacobian           stage(k): [dynamics; constraints] x [x_k, u_k, p]
  //                      next_state(k): dynamics x x_{k+1}
  //                      initial(): initial rows x x_0
  //   residual Jacobian  stage(k): residuals x [x_k, u_k, p]
  //   Hessian            stage(k): [x_k, u_k, p] x [x_k, u_k, p], symmetric
  //
  // In the Hessian every stage has its own p x p block, and the matrix is their
  // sum. An Nlp that writes H(p, p) through ref() writes to stage 0's block.
  //
  // next_state(k) is -I for Euclidean states, and always invertible.
  static StoredMatrix OcpJacobian(std::shared_ptr<const OcpOffsets> offsets);
  static StoredMatrix OcpResidualJacobian(
      std::shared_ptr<const OcpOffsets> offsets);
  static StoredMatrix OcpHessian(std::shared_ptr<const OcpOffsets> offsets);

  Index rows() const { return rows_; }
  Index cols() const { return cols_; }
  bool symmetric() const { return symmetric_; }
  bool is_dense() const { return index_ == nullptr && !is_ocp(); }
  bool is_ocp() const { return offsets_ != nullptr; }

  // The whole matrix, for user code.
  MatrixRef ref();

  // Every stored value, contiguous. Dense matrices are column-major.
  Eigen::VectorXd& values() {
    ForgetDiagonals();
    return values_;
  }
  const Eigen::VectorXd& values() const { return values_; }

  // Dense layout only.
  ConstDenseMap dense() const;
  DenseMap dense();

  // Sparse and OCP layouts only. That of an OCP layout is made when somebody
  // first asks for it, from any thread: sorting so many entries takes longer
  // than some solves, and solvers that work by stages never need it.
  const SparseIndex& index() const { return is_ocp() ? OcpIndex() : *index_; }

  // OCP layout only.
  const OcpOffsets& ocp() const { return *offsets_; }
  ConstDenseMap stage(Index k) const { return View(stage_[k]); }
  DenseMap stage(Index k) { return View(stage_[k]); }
  ConstDenseMap next_state(Index k) const { return View(next_[k]); }
  DenseMap next_state(Index k) {
    next_is_diagonal_[k] = 0;
    return View(next_[k]);
  }
  // Whether next_state(k) is known to be zero off its diagonal, as it is for
  // Euclidean states. Products then read only the diagonal. Whoever fills the
  // block says so, afterwards: writing access to it, or to all values, takes
  // that back.
  bool next_is_diagonal(Index k) const { return next_is_diagonal_[k] != 0; }
  void SetNextIsDiagonal(Index k) { next_is_diagonal_[k] = 1; }
  ConstDenseMap initial() const { return View(initial_); }
  DenseMap initial() { return View(initial_); }

  // y += scale * A * x. Uses both triangles of a symmetric matrix.
  void MultiplyAdd(double scale, const ConstVectorRef& x, VectorRef y) const;
  // y += scale * A' * x.
  void TransposeMultiplyAdd(double scale, const ConstVectorRef& x,
                            VectorRef y) const;
  // Both at once, which is faster for control problems:
  //   rows += A * x,   cols -= A' * y.
  void ApplyBoth(const ConstVectorRef& x, const ConstVectorRef& y,
                 VectorRef rows, VectorRef cols) const;

  // The full matrix, with both triangles filled in. Slow; for tests and the
  // reference solver.
  Eigen::MatrixXd ToDense() const;

 private:
  struct Block {
    Index offset = 0;
    Index rows = 0;
    Index cols = 0;
  };

  ConstDenseMap View(const Block& b) const {
    return ConstDenseMap(values_.data() + b.offset, b.rows, b.cols,
                         Eigen::OuterStride<>(b.rows));
  }
  DenseMap View(const Block& b) {
    return DenseMap(values_.data() + b.offset, b.rows, b.cols,
                    Eigen::OuterStride<>(b.rows));
  }

  // Shared by copies.
  struct LazyIndex {
    std::once_flag once;
    std::shared_ptr<const SparseIndex> index;
  };
  const SparseIndex& OcpIndex() const;

  void ForgetDiagonals() {
    for (unsigned char& known : next_is_diagonal_) known = 0;
  }

  template <bool kTranspose>
  void Apply(double scale, const ConstVectorRef& x, VectorRef y) const;
  template <bool kTranspose>
  void ApplyBlocks(double scale, const ConstVectorRef& x, VectorRef y) const;

  Index rows_ = 0;
  Index cols_ = 0;
  bool symmetric_ = false;
  Eigen::VectorXd values_;
  std::shared_ptr<const SparseIndex> index_;  // Sparse layout only.
  std::shared_ptr<LazyIndex> ocp_index_;
  std::shared_ptr<const OcpOffsets> offsets_;
  std::vector<Block> stage_;
  std::vector<Block> next_;
  std::vector<unsigned char> next_is_diagonal_;  // By stage.
  Block initial_;
};

// Calls visit(row, col, value) for each entry, the lower triangle if symmetric.
template <typename Visit>
void ForEachEntry(const StoredMatrix& matrix, const Visit& visit) {
  const double* values = matrix.values().data();
  if (matrix.is_dense()) {
    for (Index j = 0; j < matrix.cols(); ++j) {
      const double* column = values + j * matrix.rows();
      for (Index i = matrix.symmetric() ? j : 0; i < matrix.rows(); ++i) {
        visit(i, j, column[i]);
      }
    }
    return;
  }
  const SparseIndex& index = matrix.index();
  for (Index j = 0; j < matrix.cols(); ++j) {
    for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
      visit(index.row[p], j, values[index.position[p]]);
    }
  }
}

}  // namespace slop
