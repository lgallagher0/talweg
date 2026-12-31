#include "talweg/linalg/qdldl_factors.h"

#include <algorithm>
#include <utility>

#include "Eigen/OrderingMethods"
#include "Eigen/SparseCore"

namespace talweg {

absl::Status QdldlFactors::Analyze(const SymmetricPattern& pattern) {
  const int size = pattern.size();
  // Where each row of the matrix goes.
  std::vector<int> new_place(size);
  old_place_.clear();
  if (size > 0) {
    std::vector<double> ones(pattern.num_entries(), 1.0);
    const Eigen::SparseMatrix<double> lower =
        Eigen::Map<const Eigen::SparseMatrix<double>>(
            size, size, pattern.num_entries(), pattern.col_start.data(),
            pattern.row.data(), ones.data());
    Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> order;
    Eigen::AMDOrdering<int>()(lower.selfadjointView<Eigen::Lower>(), order);
    old_place_.assign(order.indices().begin(), order.indices().end());
    for (int i = 0; i < size; ++i) new_place[old_place_[i]] = i;
  }

  // The upper triangle of the permuted matrix.
  col_start_.assign(size + 1, 0);
  const auto for_each_entry = [&](const auto& visit) {
    for (int j = 0; j < size; ++j) {
      for (int p = pattern.col_start[j]; p < pattern.col_start[j + 1]; ++p) {
        const int a = new_place[pattern.row[p]];
        const int b = new_place[j];
        visit(p, std::min(a, b), std::max(a, b));
      }
    }
  };
  for_each_entry([&](int, int, int col) { ++col_start_[col + 1]; });
  for (int j = 0; j < size; ++j) col_start_[j + 1] += col_start_[j];
  row_.resize(pattern.num_entries());
  source_.resize(pattern.num_entries());
  std::vector<int> next(col_start_.begin(), col_start_.end() - 1);
  for_each_entry([&](int p, int row, int col) {
    row_[next[col]] = row;
    source_[next[col]++] = p;
  });

  work_int_.resize(3 * size);
  work_bool_.resize(size);
  work_.resize(size);
  l_count_.resize(size);
  tree_.resize(size);
  d_.resize(size);
  d_inverse_.resize(size);
  l_start_.resize(size + 1);
  values_.resize(pattern.num_entries());
  const int num_entries =
      size == 0 ? 0
                : QDLDL_etree(size, col_start_.data(), row_.data(),
                              work_int_.data(), l_count_.data(), tree_.data());
  if (num_entries < 0) {
    return absl::ResourceExhaustedError("the factors have too many entries");
  }
  l_row_.resize(num_entries);
  l_values_.resize(num_entries);
  return absl::OkStatus();
}

bool QdldlFactors::Factor(const Eigen::VectorXd& k) {
  if (d_.size() == 0) return true;
  for (size_t p = 0; p < source_.size(); ++p) values_[p] = k[source_[p]];
  return QDLDL_factor(static_cast<int>(d_.size()), col_start_.data(),
                      row_.data(), values_.data(), l_start_.data(),
                      l_row_.data(), l_values_.data(), d_.data(),
                      d_inverse_.data(), l_count_.data(), tree_.data(),
                      work_bool_.data(), work_int_.data(), work_.data()) >= 0;
}

void QdldlFactors::Solve(Eigen::Ref<Eigen::MatrixXd> rhs) {
  const int size = static_cast<int>(d_.size());
  if (size == 0) return;
  for (Index c = 0; c < rhs.cols(); ++c) {
    for (int i = 0; i < size; ++i) work_[i] = rhs(old_place_[i], c);
    QDLDL_solve(size, l_start_.data(), l_row_.data(), l_values_.data(),
                d_inverse_.data(), work_.data());
    for (int i = 0; i < size; ++i) rhs(old_place_[i], c) = work_[i];
  }
}

void QdldlFactors::PivotDirection(Index j, Eigen::VectorXd* v) {
  work_.setZero();
  work_[j] = 1.0;
  QDLDL_Ltsolve(static_cast<int>(d_.size()), l_start_.data(), l_row_.data(),
                l_values_.data(), work_.data());
  for (Index i = 0; i < d_.size(); ++i) (*v)[old_place_[i]] = work_[i];
}

}  // namespace talweg
