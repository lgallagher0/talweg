#include "talweg/linalg/sparse_kkt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "absl/strings/str_format.h"

namespace talweg {
namespace {

// Above this, 32-bit indices or memory run out.
constexpr Index kMaxEntries = 500'000'000;

absl::Status CheckLayout(const KktSystem& system) {
  for (const StoredMatrix* matrix : {system.hessian, system.jacobian}) {
    if (matrix != nullptr && matrix->is_dense() && matrix->rows() > 0) {
      return absl::InvalidArgumentError(
          "sparse linear solvers need a sparse or OCP layout");
    }
  }
  if (system.low_rank != nullptr) {
    return absl::InvalidArgumentError("low_rank needs WithLowRank");
  }
  return absl::OkStatus();
}

// Collects entries, then merges those at the same place.
class PatternBuilder {
 public:
  // Starts with the diagonal.
  explicit PatternBuilder(Index size) : size_(size) {
    for (Index j = 0; j < size; ++j) Add(j, j);
  }
  void Reserve(Index num_entries) {
    keys_.reserve(static_cast<size_t>(size_ + num_entries));
  }
  void Add(Index row, Index col) {
    keys_.push_back(static_cast<std::int64_t>(col) << 32 | row);
  }

  // Sets place[i] to the position of the i-th entry added, after the diagonal.
  SymmetricPattern Finish(std::vector<int>* place) {
    SymmetricPattern pattern;
    pattern.col_start.assign(size_ + 1, 0);
    // Counting sort by column, then a sort inside each column.
    std::vector<int> start(size_ + 1, 0);
    for (std::int64_t key : keys_) ++start[(key >> 32) + 1];
    for (Index j = 0; j < size_; ++j) start[j + 1] += start[j];
    std::vector<int> order(keys_.size());
    std::vector<int> next(start.begin(), start.end() - 1);
    for (size_t i = 0; i < keys_.size(); ++i) {
      order[next[keys_[i] >> 32]++] = static_cast<int>(i);
    }
    std::vector<int> position(keys_.size());
    for (Index j = 0; j < size_; ++j) {
      std::sort(order.begin() + start[j], order.begin() + start[j + 1],
                [&](int a, int b) { return keys_[a] < keys_[b]; });
      std::int64_t last = -1;
      for (int p = start[j]; p < start[j + 1]; ++p) {
        const std::int64_t key = keys_[order[p]];
        if (key != last) pattern.row.push_back(static_cast<int>(key));
        last = key;
        position[order[p]] = pattern.num_entries() - 1;
      }
      pattern.col_start[j + 1] = pattern.num_entries();
    }
    place->assign(position.begin() + size_, position.end());
    return pattern;
  }

 private:
  Index size_;
  std::vector<std::int64_t> keys_;  // col * 2^32 + row.
};

}  // namespace

void ScaledRowMax(const SymmetricPattern& pattern, const Eigen::VectorXd& k,
                  const VectorRef& scale, VectorRef result) {
  result.setZero();
  for (int j = 0; j < pattern.size(); ++j) {
    double largest = result[j];
    for (int p = pattern.col_start[j]; p < pattern.col_start[j + 1]; ++p) {
      const int i = pattern.row[p];
      const double value = std::abs(k[p]) * scale[i] * scale[j];
      largest = std::max(largest, value);
      result[i] = std::max(result[i], value);
    }
    result[j] = std::max(result[j], largest);
  }
}

void ApplyScale(const SymmetricPattern& pattern, const VectorRef& scale,
                Eigen::VectorXd* k) {
  for (int j = 0; j < pattern.size(); ++j) {
    for (int p = pattern.col_start[j]; p < pattern.col_start[j + 1]; ++p) {
      (*k)[p] *= scale[pattern.row[p]] * scale[j];
    }
  }
}

void Multiply(const SymmetricPattern& pattern, const Eigen::VectorXd& k,
              const VectorRef& x, VectorRef product, VectorRef size) {
  product.setZero();
  size.setZero();
  const auto add = [&](int row, double term) {
    product[row] += term;
    size[row] += std::abs(term);
  };
  for (int j = 0; j < pattern.size(); ++j) {
    for (int p = pattern.col_start[j]; p < pattern.col_start[j + 1]; ++p) {
      const int i = pattern.row[p];
      add(i, k[p] * x[j]);
      if (i != j) add(j, k[p] * x[i]);
    }
  }
}

absl::Status SparseKkt::Analyze(const KktSystem& system) {
  if (absl::Status status = CheckLayout(system); !status.ok()) return status;
  const Index n = system.num_steps();
  const Index m = system.num_rows();
  const SparseIndex* hessian =
      system.hessian != nullptr && !system.hessian->is_dense()
          ? &system.hessian->index()
          : nullptr;
  const SparseIndex* jacobian =
      system.jacobian->is_dense() ? nullptr : &system.jacobian->index();
  const Index from_hessian = hessian == nullptr ? 0 : hessian->num_entries();
  const Index from_jacobian = jacobian == nullptr ? 0 : jacobian->num_entries();
  if (n + m + from_hessian + from_jacobian > kMaxEntries) {
    return absl::ResourceExhaustedError("the KKT matrix has too many entries");
  }

  PatternBuilder builder(n + m);
  builder.Reserve(from_hessian + from_jacobian);
  for (Index j = 0; hessian != nullptr && j < n; ++j) {
    for (Index p = hessian->col_start[j]; p < hessian->col_start[j + 1]; ++p) {
      builder.Add(hessian->row[p], j);
    }
  }
  for (Index j = 0; jacobian != nullptr && j < n; ++j) {
    for (Index p = jacobian->col_start[j]; p < jacobian->col_start[j + 1];
         ++p) {
      builder.Add(n + jacobian->row[p], j);
    }
  }
  std::vector<int> place;
  pattern_ = builder.Finish(&place);
  hessian_place_.assign(place.begin(), place.begin() + from_hessian);
  jacobian_place_.assign(place.begin() + from_hessian, place.end());
  values_.setZero(pattern_.num_entries());
  return absl::OkStatus();
}

bool SparseKkt::Build(const KktSystem& system) {
  const Index n = system.num_steps();
  const Index m = system.num_rows();
  values_.setZero();
  if (system.hessian != nullptr && !hessian_place_.empty()) {
    const SparseIndex& index = system.hessian->index();
    const double* from = system.hessian->values().data();
    for (Index j = 0; j < n; ++j) {
      if (system.is_pinned(j)) continue;
      for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
        if (system.is_pinned(index.row[p])) continue;
        values_[hessian_place_[p]] += from[index.position[p]];
      }
    }
  }
  if (!jacobian_place_.empty()) {
    const SparseIndex& index = system.jacobian->index();
    const double* from = system.jacobian->values().data();
    for (Index j = 0; j < n; ++j) {
      if (system.is_pinned(j)) continue;
      for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
        if (system.kinds[index.row[p]] == RowKind::kInactive) continue;
        values_[jacobian_place_[p]] += from[index.position[p]];
      }
    }
  }
  for (Index j = 0; j < n; ++j) {
    double& entry = values_[pattern_.col_start[j]];
    entry = system.is_pinned(j) ? 1.0 : entry + system.diagonal[j];
  }
  for (Index i = 0; i < m; ++i) {
    double& entry = values_[pattern_.col_start[n + i]];
    switch (system.kinds[i]) {
      case RowKind::kExact:
        entry = -system.dual_regularization;
        break;
      case RowKind::kInactive:
        entry = -1.0;
        break;
      default:
        entry = -system.d[i];
    }
  }
  return values_.allFinite();
}

absl::Status CondensedKkt::Analyze(const KktSystem& system) {
  if (absl::Status status = CheckLayout(system); !status.ok()) return status;
  const Index n = system.num_steps();
  const Index m = system.num_rows();

  // The Jacobian by rows. Going through columns in order leaves each row
  // sorted, so repeated entries are next to each other.
  std::vector<Index> count(m, 0);
  std::vector<int> last_col(m, -1);
  Index num_jacobian = 0;
  row_start_.assign(m + 1, 0);
  if (!system.jacobian->is_dense()) {
    const SparseIndex& index = system.jacobian->index();
    num_jacobian = index.num_entries();
    for (Index j = 0; j < n; ++j) {
      for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
        const Index i = index.row[p];
        if (last_col[i] != j) ++count[i];
        last_col[i] = static_cast<int>(j);
      }
    }
  }
  Index num_products = 0;
  for (Index i = 0; i < m; ++i) {
    row_start_[i + 1] = row_start_[i] + static_cast<int>(count[i]);
    num_products += count[i] * (count[i] + 1) / 2;
  }
  const Index num_hessian =
      system.hessian == nullptr || system.hessian->is_dense()
          ? 0
          : system.hessian->index().num_entries();
  if (n + num_hessian + num_products > kMaxEntries) {
    return absl::ResourceExhaustedError(absl::StrFormat(
        "folding the rows into the Hessian takes %d products; use LDL",
        num_products));
  }
  row_col_.resize(row_start_[m]);
  row_values_.setZero(row_start_[m]);
  row_place_.resize(num_jacobian);
  if (num_jacobian > 0) {
    const SparseIndex& index = system.jacobian->index();
    std::vector<int> next(row_start_.begin(), row_start_.end() - 1);
    for (Index j = 0; j < n; ++j) {
      for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
        const Index i = index.row[p];
        if (next[i] == row_start_[i] || row_col_[next[i] - 1] != j) {
          row_col_[next[i]++] = static_cast<int>(j);
        }
        row_place_[p] = next[i] - 1;
      }
    }
  }

  PatternBuilder builder(n);
  builder.Reserve(num_hessian + num_products);
  if (num_hessian > 0) {
    const SparseIndex& index = system.hessian->index();
    for (Index j = 0; j < n; ++j) {
      for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
        builder.Add(index.row[p], j);
      }
    }
  }
  for (Index i = 0; i < m; ++i) {
    for (int a = row_start_[i]; a < row_start_[i + 1]; ++a) {
      for (int b = a; b < row_start_[i + 1]; ++b) {
        builder.Add(row_col_[b], row_col_[a]);
      }
    }
  }
  std::vector<int> place;
  pattern_ = builder.Finish(&place);
  hessian_place_.assign(place.begin(), place.begin() + num_hessian);
  product_place_.assign(place.begin() + num_hessian, place.end());
  values_.setZero(pattern_.num_entries());
  inverse_d_.setZero(m);
  work_.setZero(m);
  return absl::OkStatus();
}

bool CondensedKkt::Build(const KktSystem& system) {
  system_ = &system;
  const Index n = system.num_steps();
  const Index m = system.num_rows();
  values_.setZero();
  if (system.hessian != nullptr && !hessian_place_.empty()) {
    const SparseIndex& index = system.hessian->index();
    const double* from = system.hessian->values().data();
    for (Index j = 0; j < n; ++j) {
      if (system.is_pinned(j)) continue;
      for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
        if (system.is_pinned(index.row[p])) continue;
        values_[hessian_place_[p]] += from[index.position[p]];
      }
    }
  }
  if (!row_place_.empty()) {
    row_values_.setZero();
    const SparseIndex& index = system.jacobian->index();
    const double* from = system.jacobian->values().data();
    for (Index j = 0; j < n; ++j) {
      if (system.is_pinned(j)) continue;
      for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
        row_values_[row_place_[p]] += from[index.position[p]];
      }
    }
  }
  const int* place = product_place_.data();
  for (Index i = 0; i < m; ++i) {
    const int end = row_start_[i + 1];
    if (system.kinds[i] == RowKind::kInactive) {
      inverse_d_[i] = 0.0;
      const int count = end - row_start_[i];
      place += static_cast<Index>(count) * (count + 1) / 2;
      continue;
    }
    inverse_d_[i] =
        1.0 / (system.kinds[i] == RowKind::kExact ? system.dual_regularization
                                                  : system.d[i]);
    for (int a = row_start_[i]; a < end; ++a) {
      const double value = inverse_d_[i] * row_values_[a];
      for (int b = a; b < end; ++b) {
        values_[*place++] += value * row_values_[b];
      }
    }
  }
  for (Index j = 0; j < n; ++j) {
    double& entry = values_[pattern_.col_start[j]];
    entry = system.is_pinned(j) ? 1.0 : entry + system.diagonal[j];
  }
  return values_.allFinite();
}

void CondensedKkt::Reduce(Eigen::Ref<Eigen::MatrixXd> rhs) const {
  const Index n = system_->num_steps();
  const Index m = system_->num_rows();
  for (Index c = 0; c < rhs.cols(); ++c) {
    work_ = inverse_d_.cwiseProduct(rhs.col(c).tail(m));
    system_->jacobian->TransposeMultiplyAdd(1.0, work_, rhs.col(c).head(n));
    for (Index j = 0; j < n; ++j) {
      if (system_->is_pinned(j)) rhs(j, c) = 0.0;
    }
  }
}

void CondensedKkt::Expand(Eigen::Ref<Eigen::MatrixXd> solution) const {
  const Index n = system_->num_steps();
  const Index m = system_->num_rows();
  for (Index c = 0; c < solution.cols(); ++c) {
    auto y = solution.col(c).tail(m);
    work_ = -y;
    system_->jacobian->MultiplyAdd(1.0, solution.col(c).head(n), work_);
    y = inverse_d_.cwiseProduct(work_);
  }
}

}  // namespace talweg
