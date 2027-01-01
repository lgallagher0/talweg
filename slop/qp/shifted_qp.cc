#include "slop/qp/shifted_qp.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace slop {
namespace {

// Relative to the size of the Hessian, more negative eigenvalues than this
// count.
constexpr double kZeroCurvature = 1e-8;

double MaxAbs(const Eigen::SparseMatrix<double>& m) {
  return m.nonZeros() == 0 ? 0.0 : m.coeffs().abs().maxCoeff();
}

bool IsHardEquality(const QpProblem& qp, Index i) {
  return qp.row_lower[i] == qp.row_upper[i] && !qp.is_soft(i);
}

}  // namespace

absl::Status ShiftedQp::Setup(const QpProblem& qp) {
  problem_ = qp;
  if (qp.hessian == nullptr) return convex_->Setup(problem_);
  units_ = qp.step_size;
  if (units_.size() == 0) units_.setOnes(qp.a->cols());
  is_analyzed_ = false;
  is_equality_.resize(qp.a->rows());
  for (Index i = 0; i < qp.a->rows(); ++i) {
    is_equality_[i] = IsHardEquality(qp, i);
  }
  if (!convex_matrix_) {
    in_e_ = is_equality_;
    convex_hessian_ = *qp.hessian;
    problem_.hessian = &convex_hessian_;
    return convex_->Setup(problem_);
  }
  ChooseRows(qp);
  Load(qp);
  sum_ = hessian_ + product_;
  SparsityPattern pattern;
  for (int j = 0; j < sum_.outerSize(); ++j) {
    for (Sparse::InnerIterator it(sum_, j); it; ++it) {
      pattern.nonzeros.emplace_back(it.row(), it.col());
    }
  }
  convex_hessian_ = StoredMatrix::Sparse(sum_.rows(), sum_.cols(), pattern,
                                         /*symmetric=*/true);
  problem_.hessian = &convex_hessian_;
  return convex_->Setup(problem_);
}

// Takes the shortest rows first, until their products have many more entries
// than the matrices of the QP. The dynamics of a robot need a factor of 10 to
// 50, much of it in the same places.
void ShiftedQp::ChooseRows(const QpProblem& qp) {
  constexpr Index kMaxFill = 100;
  const Index m = qp.a->rows();
  in_e_.assign(m, 0);
  std::vector<Index> count(m, 0);
  Index size = qp.a->cols();
  ForEachEntry(*qp.hessian, [&](Index, Index, double) { ++size; });
  ForEachEntry(*qp.a, [&](Index i, Index, double) {
    ++count[i];
    ++size;
  });
  std::vector<Index> order;
  for (Index i = 0; i < m; ++i) {
    if (is_equality_[i]) order.push_back(i);
  }
  std::stable_sort(order.begin(), order.end(),
                   [&](Index a, Index b) { return count[a] < count[b]; });
  Index fill = 0;
  for (const Index i : order) {
    fill += count[i] * (count[i] + 1) / 2;
    if (fill > kMaxFill * size) break;
    in_e_[i] = 1;
  }
}

void ShiftedQp::Load(const QpProblem& qp) {
  // Zeros stay in the patterns, so that they never change.
  const Index n = qp.a->cols();
  std::vector<Eigen::Triplet<double>> entries;
  for (Index j = 0; j < n; ++j) entries.emplace_back(j, j, qp.diagonal[j]);
  ForEachEntry(*qp.hessian, [&](Index i, Index j, double value) {
    entries.emplace_back(i, j, value);
  });
  hessian_.resize(n, n);
  hessian_.setFromTriplets(entries.begin(), entries.end());
  hessian_ = units_.asDiagonal() * hessian_ * units_.asDiagonal();
  size_ = std::max(1.0, MaxAbs(hessian_));

  entries.clear();
  if (kkt_solver_ != nullptr) {
    // Of length 1, so that no row needs a larger weight than others.
    row_norm_.setZero(qp.a->rows());
    ForEachEntry(*qp.a, [&](Index i, Index j, double value) {
      row_norm_[i] = std::hypot(row_norm_[i], value * units_[j]);
    });
    row_norm_ = (row_norm_.array() > 0.0).select(row_norm_, 1.0);
    ForEachEntry(*qp.a, [&](Index i, Index j, double value) {
      if (in_e_[i])
        entries.emplace_back(i, j, value * units_[j] / row_norm_[i]);
    });
  }
  equalities_.resize(qp.a->rows(), n);
  equalities_.setFromTriplets(entries.begin(), entries.end());
  const Sparse full = equalities_.transpose() * equalities_;
  product_ = full.triangularView<Eigen::Lower>();
}

bool ShiftedQp::IsPositive(double shift, double weight) {
  sum_ = hessian_ + weight * product_;
  // Convex solvers need a margin.
  cholesky_.setShift(shift - 1e-9 * size_);
  if (!is_analyzed_) {
    cholesky_.analyzePattern(sum_);
    is_analyzed_ = true;
  }
  cholesky_.factorize(sum_);
  return cholesky_.info() == Eigen::Success;
}

bool ShiftedQp::IsPositiveOnNullSpace(const QpProblem& qp, double shift) {
  kkt_.hessian = qp.hessian;
  kkt_.jacobian = qp.a;
  kkt_.Reset();
  kkt_.diagonal = qp.diagonal.array() + shift / units_.array().square();
  for (Index i = 0; i < qp.a->rows(); ++i) {
    if (in_e_[i]) continue;
    // As good as inactive, which Riccati does not allow for dynamics.
    kkt_.kinds[i] = RowKind::kRegularized;
    kkt_.d[i] = 1e12;
  }
  FactorStatus status = kkt_solver_->Factor(kkt_).status;
  kkt_.same_rows = true;
  if (status == FactorStatus::kSingular) {
    kkt_.dual_regularization = 1e-8;
    kkt_.same_rows = false;
    status = kkt_solver_->Factor(kkt_).status;
  }
  return status == FactorStatus::kOk;
}

double ShiftedQp::NextShift(double shift) const {
  if (shift == 0.0) {
    return last_shift_ == 0.0
               ? options_.initial
               : std::max(options_.min, last_shift_ / options_.shrink);
  }
  return shift * (last_shift_ == 0.0 ? Shift::kFirstGrowth : options_.growth);
}

bool ShiftedQp::TryShift(const QpProblem& qp, double shift) {
  weight_ = 0.0;
  if (!convex_matrix_) return IsPositiveOnNullSpace(qp, shift);
  if (MaxAbs(product_) == 0.0) return IsPositive(shift, 0.0);
  if (!IsPositiveOnNullSpace(qp, shift)) return false;
  // Larger weights would cost the convex solver too much accuracy.
  for (const double weight : {1.0, 10.0, 100.0, 1000.0}) {
    if (IsPositive(shift, weight * size_)) {
      weight_ = weight * size_;
      return true;
    }
  }
  return false;
}

bool ShiftedQp::NeedsShift(const QpProblem& qp) {
  if (qp.hessian == nullptr) return false;
  kkt_.same_rows = false;
  if (!convex_matrix_) return !TryShift(qp, 0.0);
  Load(qp);
  return !IsPositive(kZeroCurvature * size_, 0.0) && !TryShift(qp, 0.0);
}

bool ShiftedQp::Convexify(const QpProblem& qp) {
  // Steps shrink as the shift grows, and trying one is cheap next to a QP. So
  // the search goes on until the shift is at most this much too large. Much
  // closer, and the convex QP is almost singular.
  constexpr double kPrecision = 4.0;
  shift_ = 0.0;
  weight_ = 0.0;
  // Others have used the solver since the last QP. Only the shift changes here.
  kkt_.same_rows = false;
  // Zero curvature is fine, since convex solvers regularize. sum_ stays without
  // this shift.
  if (convex_matrix_ && IsPositive(kZeroCurvature * size_, 0.0)) return true;
  double failed = 0.0;
  while (!TryShift(qp, shift_)) {
    failed = shift_;
    shift_ = NextShift(shift_);
    if (!(shift_ <= options_.max) || qp.is_late()) return false;
  }
  bool is_current = true;  // sum_ and weight_ belong to shift_.
  while (failed > 0.0 && shift_ > kPrecision * failed && !qp.is_late()) {
    const double middle = std::sqrt(failed * shift_);
    is_current = TryShift(qp, middle);
    (is_current ? shift_ : failed) = middle;
  }
  if (!is_current && !TryShift(qp, shift_)) return false;
  if (shift_ > 0.0) last_shift_ = shift_;
  return true;
}

void ShiftedQp::Solve(const QpProblem& qp, double tolerance,
                      const QpResult* warm_start, QpResult* result) {
  problem_ = qp;
  if (qp.hessian != nullptr) {
    // Rounding far from a solution can make different bounds equal for a while.
    bool is_new = !qp.same_matrices;
    for (size_t i = 0; i < is_equality_.size(); ++i) {
      if (is_equality_[i] == IsHardEquality(qp, i)) continue;
      if (!Setup(qp).ok()) {
        result->status = QpStatus::kFailed;
        return;
      }
      is_new = true;
      break;
    }
    if (is_new) {
      if (convex_matrix_) Load(qp);
      is_convex_ = Convexify(qp);
      if (convex_matrix_) {
        if (is_convex_) {
          const Eigen::VectorXd inverse = units_.cwiseInverse();
          sum_ = inverse.asDiagonal() * sum_ * inverse.asDiagonal();
          convex_hessian_.values() = sum_.coeffs();
        }
      } else {
        convex_hessian_.values() = qp.hessian->values();
      }
      problem_.same_matrices = false;
    }
    if (!is_convex_) {
      result->status = qp.is_late() ? QpStatus::kTimeLimit : QpStatus::kFailed;
      return;
    }
    problem_.hessian = &convex_hessian_;
    if (convex_matrix_) problem_.diagonal.setZero();  // It is in the matrix.
    problem_.diagonal.array() += shift_ / units_.array().square();
    if (weight_ > 0.0) {
      Eigen::VectorXd target = Eigen::VectorXd::Zero(qp.a->rows());
      for (Index i = 0; i < target.size(); ++i) {
        if (in_e_[i]) target[i] = qp.row_lower[i] / row_norm_[i];
      }
      problem_.gradient.array() *= units_.array();
      problem_.gradient -= weight_ * (equalities_.transpose() * target);
      problem_.gradient.array() /= units_.array();
    }
  }
  if (!problem_.same_matrices) {
    double size = 1.0;
    if (problem_.gradient.size() > 0) {
      size = std::max(size, problem_.gradient.lpNorm<Eigen::Infinity>());
    }
    for (const double weight : problem_.row_weight) {
      if (std::isfinite(weight)) size = std::max(size, weight);
    }
    scale_ = 1.0 / size;
    if (problem_.hessian != nullptr) convex_hessian_.values() *= scale_;
  }
  problem_.diagonal *= scale_;
  problem_.gradient *= scale_;
  problem_.row_weight *= scale_;
  QpResult start;
  if (warm_start != nullptr) {
    start = *warm_start;
    start.y *= scale_;
    start.z *= scale_;
  }
  convex_->Solve(problem_, tolerance, warm_start != nullptr ? &start : nullptr,
                 result);
  // PIQP measures its residuals with slacks, whose rounding errors alone are
  // 2e-9 on `opf_case1888_rte__api`, where it is asked for 1e-9.
  if (result->status == QpStatus::kIterationLimit &&
      CheckQp(problem_, *result).largest() <= kUsableQpError) {
    result->status = QpStatus::kSolved;
  }
  result->y /= scale_;
  result->z /= scale_;
}

}  // namespace slop
