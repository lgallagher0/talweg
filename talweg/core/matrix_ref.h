#pragma once

#include <vector>

#include "absl/types/span.h"
#include "talweg/core/types.h"

namespace talweg {

// Compressed columns that point into an array of values kept in another order.
// Entries that share a row and column are summed by every reader.
struct SparseIndex {
  Index rows = 0;
  Index cols = 0;
  std::vector<Index> col_start;  // Size cols + 1.
  std::vector<Index> row;        // Sorted within each column.
  std::vector<Index> position;   // Where the value is stored.

  Index num_entries() const { return static_cast<Index>(row.size()); }

  // Position of the first entry at (row, col), or -1 if there is none.
  Index Find(Index row, Index col) const;
};

// A view that user code writes a derivative through. Cheap to copy.
//
//   jacobian(row, col) = value    works in every layout
//   jacobian.dense()              an Eigen map, for dense blocks
//   jacobian.values()             the stored entries, for sparse matrices, in
//                                 the order the user listed them
//
// Everything a Stage writes is a dense block. An Nlp gets a dense block with
// DenseLayout and a sparse view otherwise.
class MatrixRef {
 public:
  using DenseMap = Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>>;

  // A column-major dense block.
  MatrixRef(double* data, Index rows, Index cols, Index stride)
      : data_(data), rows_(rows), cols_(cols), stride_(stride) {}

  MatrixRef(Eigen::MatrixXd& matrix)  // NOLINT: implicit, like Eigen::Ref.
      : MatrixRef(matrix.data(), matrix.rows(), matrix.cols(), matrix.rows()) {}

  // `index` must outlive the view.
  MatrixRef(double* values, Index num_values, const SparseIndex* index)
      : data_(values),
        rows_(index->rows),
        cols_(index->cols),
        stride_(num_values),
        index_(index) {}

  Index rows() const { return rows_; }
  Index cols() const { return cols_; }
  bool is_dense() const { return index_ == nullptr; }

  // Writing outside the sparsity pattern is a bug in the caller. It stops the
  // program when assertions are on. Otherwise the value is dropped, and a solve
  // fails if this was a Jacobian.
  double& operator()(Index row, Index col) const {
    eigen_assert(row >= 0 && row < rows_ && col >= 0 && col < cols_);
    if (index_ == nullptr) return data_[row + col * stride_];
    const Index position = index_->Find(row, col);
    eigen_assert(position >= 0 && "entry is not in the sparsity pattern");
    return position >= 0 ? data_[position] : dropped_;
  }

  DenseMap dense() const {
    eigen_assert(is_dense());
    return DenseMap(data_, rows_, cols_, Eigen::OuterStride<>(stride_));
  }

  absl::Span<double> values() const {
    eigen_assert(!is_dense());
    return absl::MakeSpan(data_, static_cast<size_t>(stride_));
  }

  // Whether anything but zero was written outside the pattern.
  bool dropped_values() const { return dropped_ != 0.0; }

  // Part of a dense block.
  MatrixRef Block(Index row, Index col, Index rows, Index cols) const {
    eigen_assert(is_dense() && row + rows <= rows_ && col + cols <= cols_);
    // Null if this has no entries.
    double* first = data_ == nullptr ? nullptr : data_ + row + col * stride_;
    return MatrixRef(first, rows, cols, stride_);
  }

 private:
  double* data_;
  Index rows_;
  Index cols_;
  Index stride_;  // Outer stride if dense, number of values if sparse.
  const SparseIndex* index_ = nullptr;
  mutable double dropped_ = 0.0;
};

}  // namespace talweg
