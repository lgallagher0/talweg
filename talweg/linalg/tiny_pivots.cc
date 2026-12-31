#include "talweg/linalg/tiny_pivots.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace talweg {
namespace {

// Entries this much smaller than the largest are roundoff in a direction.
constexpr double kNoise = 1e-12;

void Clean(VectorRef v) {
  const double noise = kNoise * v.lpNorm<Eigen::Infinity>();
  for (double& value : v) {
    if (std::abs(value) <= noise) value = 0.0;
  }
}

// size = |J| |v|
void AbsoluteProduct(const StoredMatrix& jacobian, const ConstVectorRef& v,
                     VectorRef size) {
  size.setZero();
  const double* values = jacobian.values().data();
  for (Index j = 0; j < jacobian.cols(); ++j) {
    const double factor = std::abs(v[j]);
    if (factor == 0.0) continue;
    if (jacobian.is_dense()) {
      for (Index i = 0; i < jacobian.rows(); ++i) {
        size[i] += factor * std::abs(values[j * jacobian.rows() + i]);
      }
      continue;
    }
    const SparseIndex& index = jacobian.index();
    for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
      size[index.row[p]] += factor * std::abs(values[index.position[p]]);
    }
  }
}

}  // namespace

void TinyPivots::Add(const ConstVectorRef& v) {
  if (count_ == 0) directions_.resize(v.size(), 8);
  if (count_ == directions_.cols()) {
    directions_.conservativeResize(Eigen::NoChange, 2 * count_);
  }
  directions_.col(count_++) = v;
}

void TinyPivots::Resolve(MultiplyRef multiply, Inertia* inertia) {
  if (count_ == 0) return;
  auto v = directions_.leftCols(count_);
  product_.resize(v.rows(), count_);
  size_.resize(v.rows());
  work_.resize(v.rows());
  if (count_ > 1) {
    // Makes them orthogonal with respect to K.
    for (int c = 0; c < count_; ++c) {
      Clean(v.col(c));
      multiply(v.col(c), product_.col(c), size_);
    }
    eigen_.compute(v.transpose() * product_);
    v = (v * eigen_.eigenvectors()).eval();
  }
  curvature_.resize(count_);
  for (int c = 0; c < count_; ++c) {
    work_ = v.col(c);
    Clean(work_);
    multiply(work_, product_.col(c), size_);
    double curvature = work_.dot(product_.col(c));
    const bool cancels =
        std::abs(curvature) <= 1e-4 * work_.cwiseAbs().dot(size_);
    // Below this, it could come from roundoff in `v`.
    const bool noisy = std::abs(curvature) <= 1e-17 * work_.squaredNorm();
    if (cancels || noisy) curvature = 0.0;
    curvature_[c] = curvature;
    ++(curvature == 0.0  ? inertia->zero
       : curvature > 0.0 ? inertia->positive
                         : inertia->negative);
  }
}

void TinyPivots::AddSolution(const Eigen::MatrixXd& rhs,
                             Eigen::MatrixXd* x) const {
  for (int t = 0; t < count_; ++t) {
    if (curvature_[t] == 0.0) continue;
    for (Index c = 0; c < rhs.cols(); ++c) {
      const double part = directions_.col(t).dot(rhs.col(c));
      x->col(c) += part / curvature_[t] * directions_.col(t);
    }
  }
}

bool PivotsAreCertain(
    const KktSystem& system, const Eigen::VectorXd& pivots,
    absl::FunctionRef<const Eigen::VectorXd&(Index j)> direction) {
  // Each costs a triangular solve. Rarely are there more than a few.
  constexpr size_t kMaxChecks = 30;
  const double roundoff = ZeroPivot(pivots.size());
  std::vector<std::pair<double, Index>> suspicious;
  double smallest = 1.0;
  for (Index j = 0; j < pivots.size(); ++j) {
    if (!(pivots[j] > 0.0)) return false;
    // Tiny pivots go first. By the second number alone, all pivots after a tiny
    // one would look worse than it.
    const double certainty = pivots[j] * smallest / roundoff;
    if (certainty < 1.0) {
      suspicious.emplace_back(pivots[j] < roundoff ? 0.0 : certainty, j);
    }
    smallest = std::min(smallest, pivots[j]);
  }
  if (suspicious.empty()) return true;

  const Index n = system.num_steps();
  const Index m = system.num_rows();
  Eigen::VectorXd v = Eigen::VectorXd::Zero(n + m);
  const Eigen::VectorXd zero = v;
  Eigen::VectorXd residual(n + m);
  Eigen::VectorXd row_size(m);
  std::sort(suspicious.begin(), suspicious.end());
  if (suspicious.size() > kMaxChecks) suspicious.resize(kMaxChecks);
  for (const auto& [certainty, j] : suspicious) {
    v.head(n) = direction(j);
    system.Residual(zero, v, residual);
    AbsoluteProduct(*system.jacobian, v.head(n), row_size);
    double curvature = -residual.head(n).dot(v.head(n));
    for (Index i = 0; i < m; ++i) {
      const double d = system.kinds[i] == RowKind::kExact
                           ? system.dual_regularization
                           : system.d[i];
      // A product that cancels down to roundoff is zero. With a small d it
      // could still look like curvature, and hide that K is singular.
      if (std::abs(residual[n + i]) > roundoff * row_size[i]) {
        curvature += residual[n + i] * residual[n + i] / d;
      }
    }
    if (!(curvature > 0.5 * pivots[j] && curvature < 2.0 * pivots[j])) {
      return false;
    }
  }
  return true;
}

}  // namespace talweg
