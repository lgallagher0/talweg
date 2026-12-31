#include "talweg/linalg/dense_kkt.h"

#include <algorithm>
#include <cmath>

#include "talweg/core/lapack.h"

namespace talweg {
namespace {

// A row is folded if that adds at most this many times what each of its
// variables already has. Roundoff then costs at most two digits.
constexpr double kMaxFoldRatio = 100.0;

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

}  // namespace

void DenseKkt::Analyze(const KktSystem& system) {
  num_steps_ = system.num_steps();
  num_rows_ = system.num_rows();
  // Rarely are more rows than variables worth keeping. If so, Build() allocates
  // more.
  const Index size = folding_ == Folding::kAlways
                         ? num_steps_
                         : num_steps_ + std::min(num_rows_, num_steps_ + 20);
  data_.resize(size * size);
  variables_.reserve(num_steps_);
  kept_rows_.reserve(num_rows_);
  folded_rows_.reserve(num_rows_);
  place_.resize(num_steps_ + num_rows_);
  d_.resize(num_rows_);
  inverse_d_.resize(num_rows_);
  size_of_column_.resize(num_steps_);
  weight_.resize(num_rows_);
  fold_.resize(num_steps_, num_rows_);
  work_.resize(num_steps_);
  work_rows_.resize(num_rows_);
}

bool DenseKkt::Build(const KktSystem& system, bool keep_rows) {
  system_ = &system;
  variables_.clear();
  for (Index j = 0; j < num_steps_; ++j) {
    place_[j] = -1;
    if (system.is_pinned(j)) continue;
    place_[j] = static_cast<Index>(variables_.size());
    variables_.push_back(j);
  }
  kept_rows_.clear();
  folded_rows_.clear();
  for (Index i = 0; i < num_rows_; ++i) {
    d_[i] = system.kinds[i] == RowKind::kExact ? system.dual_regularization
                                               : system.d[i];
  }

  // Rows are chosen by comparing with the Hessian, so it is built on its own
  // first and moved if rows are added below it.
  size_ = static_cast<Index>(variables_.size());
  matrix().setZero();
  AddHessian();
  ChooseRows(keep_rows);
  FoldRows();
  if (!kept_rows_.empty()) AddKeptRows();

  for (Index j = 0; j < size_; ++j) {
    if (!matrix().col(j).tail(size_ - j).allFinite()) return false;
  }
  return true;
}

void DenseKkt::AddHessian() {
  auto k = matrix();
  const KktSystem& system = *system_;
  if (system.hessian != nullptr) {
    if (system.hessian->is_dense() && size_ == num_steps_) {
      k.triangularView<Eigen::Lower>() = system.hessian->dense();
    } else {
      ForEachEntry(*system.hessian, [&](Index i, Index j, double value) {
        if (place_[i] >= 0 && place_[j] >= 0) k(place_[i], place_[j]) += value;
      });
    }
  }
  if (system.low_rank != nullptr) {
    const LowRankUpdate& update = *system.low_rank;
    for (Index c = 0; c < update.sigma.size(); ++c) {
      if (update.sigma[c] == 0.0) continue;
      for (Index b = 0; b < size_; ++b) {
        const double s = update.sigma[c] * update.u(variables_[b], c);
        for (Index a = b; a < size_; ++a) {
          k(a, b) += s * update.u(variables_[a], c);
        }
      }
    }
  }
  for (Index a = 0; a < size_; ++a) k(a, a) += system.diagonal[variables_[a]];
}

void DenseKkt::ChooseRows(bool keep_rows) {
  const KktSystem& system = *system_;
  const StoredMatrix& jacobian = *system.jacobian;
  if (folding_ == Folding::kWhenSafe && !keep_rows) {
    // weight[i] = max_j J_ij^2 / size_of_column[j], to be compared with D.
    auto size = size_of_column_.head(size_);
    size.setZero();
    const auto k = matrix();
    for (Index b = 0; b < size_; ++b) {
      double largest = std::max(size[b], std::abs(k(b, b)));
      for (Index a = b + 1; a < size_; ++a) {
        const double value = std::abs(k(a, b));
        largest = std::max(largest, value);
        size[a] = std::max(size[a], value);
      }
      size[b] = largest;
    }
    // A variable with no Hessian is defined by its weakest row instead.
    if (size_ > 0 && size.minCoeff() == 0.0) {
      auto weakest = work_.head(size_);
      weakest.setConstant(kInfinity);
      ForEachEntry(jacobian, [&](Index i, Index j, double value) {
        const Index b = place_[j];
        if (b < 0 || size[b] > 0.0 || value == 0.0 || !(d_[i] > 0.0) ||
            system.kinds[i] == RowKind::kInactive) {
          return;
        }
        weakest[b] = std::min(weakest[b], value * value / d_[i]);
      });
      for (Index b = 0; b < size_; ++b) {
        if (size[b] == 0.0 && weakest[b] < kInfinity) size[b] = weakest[b];
      }
    }
    weight_.setZero();
    ForEachEntry(jacobian, [&](Index i, Index j, double value) {
      if (place_[j] < 0 || value == 0.0) return;
      weight_[i] = std::max(weight_[i], value * value / size[place_[j]]);
    });
  }
  inverse_d_.setZero();
  for (Index i = 0; i < num_rows_; ++i) {
    place_[num_steps_ + i] = -1;
    if (system.kinds[i] == RowKind::kInactive) continue;
    const bool fold =
        !keep_rows && (folding_ == Folding::kAlways ||
                       (system.kinds[i] != RowKind::kExact && d_[i] > 0.0 &&
                        weight_[i] <= kMaxFoldRatio * d_[i]));
    if (fold) {
      place_[num_steps_ + i] = static_cast<Index>(folded_rows_.size());
      folded_rows_.push_back(i);
      inverse_d_[i] = 1.0 / d_[i];
    } else {
      kept_rows_.push_back(i);
    }
  }
}

void DenseKkt::FoldRows() {
  const Index num_folded = static_cast<Index>(folded_rows_.size());
  if (num_folded == 0) return;
  Eigen::Map<Eigen::MatrixXd> fold(fold_.data(), size_, num_folded);
  fold.setZero();
  for (Index i : folded_rows_) weight_[i] = std::sqrt(inverse_d_[i]);
  ForEachEntry(*system_->jacobian, [&](Index i, Index j, double value) {
    const Index column = place_[num_steps_ + i];
    if (column < 0 || place_[j] < 0) return;
    fold(place_[j], column) += weight_[i] * value;
  });
  for (Index i : folded_rows_) place_[num_steps_ + i] = -1;
  if (size_ == 0) return;
  lapack::SymmetricRankUpdate(size_, num_folded, fold.data(), size_,
                              data_.data(), size_);
}

void DenseKkt::AddKeptRows() {
  const Index n = size_;
  const Index size = n + static_cast<Index>(kept_rows_.size());
  if (data_.size() < size * size) data_.conservativeResize(size * size);
  // Spread the columns out, last one first.
  double* data = data_.data();
  for (Index b = n - 1; b >= 0; --b) {
    std::copy_backward(data + b * n + b, data + b * n + n, data + b * size + n);
    std::fill(data + b * size + n, data + (b + 1) * size, 0.0);
  }
  size_ = size;
  auto k = matrix();
  k.rightCols(size - n).setZero();
  for (size_t r = 0; r < kept_rows_.size(); ++r) {
    const Index a = n + static_cast<Index>(r);
    k(a, a) = -d_[kept_rows_[r]];
    place_[num_steps_ + kept_rows_[r]] = a;
  }
  ForEachEntry(*system_->jacobian, [&](Index i, Index j, double value) {
    const Index a = place_[num_steps_ + i];
    if (a < 0 || place_[j] < 0) return;
    k(a, place_[j]) += value;
  });
}

void DenseKkt::Reduce(Eigen::Ref<Eigen::MatrixXd> rhs,
                      Eigen::MatrixXd& reduced) const {
  reduced.resize(size_, rhs.cols());
  const Index n = static_cast<Index>(variables_.size());
  for (Index c = 0; c < rhs.cols(); ++c) {
    auto column = rhs.col(c);
    if (!folded_rows_.empty()) {
      work_rows_ = inverse_d_.cwiseProduct(column.tail(num_rows_));
      system_->jacobian->TransposeMultiplyAdd(1.0, work_rows_,
                                              column.head(num_steps_));
    }
    for (Index a = 0; a < n; ++a) reduced(a, c) = column[variables_[a]];
    for (Index a = n; a < size_; ++a) {
      reduced(a, c) = column[num_steps_ + kept_rows_[a - n]];
    }
  }
}

void DenseKkt::Expand(const Eigen::MatrixXd& reduced,
                      Eigen::Ref<Eigen::MatrixXd> solution) {
  const Index n = static_cast<Index>(variables_.size());
  for (Index c = 0; c < solution.cols(); ++c) {
    auto column = solution.col(c);
    column.head(num_steps_).setZero();
    for (Index a = 0; a < n; ++a) column[variables_[a]] = reduced(a, c);
    if (!folded_rows_.empty()) {
      auto y = column.tail(num_rows_);
      work_rows_ = -y;
      system_->jacobian->MultiplyAdd(1.0, column.head(num_steps_), work_rows_);
      y = inverse_d_.cwiseProduct(work_rows_);
    }
    for (Index a = n; a < size_; ++a) {
      column[num_steps_ + kept_rows_[a - n]] = reduced(a, c);
    }
  }
}

}  // namespace talweg
