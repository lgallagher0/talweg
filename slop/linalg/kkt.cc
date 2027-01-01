#include "slop/linalg/kkt.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace slop {

namespace {

double Ratio(double residual, double size) {
  return residual > 0.0 ? residual / size : 0.0;
}

// See SolveQuality::error.
double RelativeError(const KktSystem& system, const ConstVectorRef& rhs,
                     const ConstVectorRef& v, const ConstVectorRef& residual) {
  if (!residual.allFinite()) return kInfinity;
  const Index n = system.num_steps();
  const Index m = system.num_rows();
  // An inactive row's d is ignored, so it may be anything, even NaN.
  const auto size = [](const auto& values) {
    return values.size() == 0
               ? 0.0
               : values.abs().template maxCoeff<Eigen::PropagateNumbers>();
  };
  const auto scale_x = system.diagonal.array().abs().max(1.0);
  const auto scale_y = system.d.array().max(1.0);
  const double dx = size(v.head(n).array());
  const double rhs_x = size(rhs.head(n).array() / scale_x);
  const double residual_x = size(residual.head(n).array() / scale_x);
  const double y = size(v.tail(m).array());
  const double d_y = size(system.d.array() * v.tail(m).array() / scale_y);
  const double rhs_y = size(rhs.tail(m).array() / scale_y);
  const double residual_y = size(residual.tail(m).array() / scale_y);
  return std::max(Ratio(residual_x, rhs_x + dx + y),
                  Ratio(residual_y, rhs_y + dx + d_y));
}

}  // namespace

void KktSystem::Reset() {
  diagonal.setZero(num_steps());
  pinned.clear();
  kinds.assign(num_rows(), RowKind::kExact);
  d.setZero(num_rows());
  dual_regularization = 0.0;
}

void KktSystem::Residual(const ConstVectorRef& rhs, const ConstVectorRef& v,
                         VectorRef residual, KktProducts* products) const {
  const Index n = num_steps();
  const Index m = num_rows();
  const auto dx = v.head(n);
  const auto y = v.tail(m);
  auto rx = residual.head(n);
  auto ry = residual.tail(m);

  rx = rhs.head(n) - diagonal.cwiseProduct(dx);
  if (products != nullptr) {
    products->hessian_dx.setZero(n);
    if (hessian != nullptr) {
      hessian->MultiplyAdd(1.0, dx, products->hessian_dx);
      rx -= products->hessian_dx;
    }
  } else if (hessian != nullptr) {
    hessian->MultiplyAdd(-1.0, dx, rx);
  }
  if (low_rank != nullptr) {
    for (Index c = 0; c < low_rank->sigma.size(); ++c) {
      const auto u = low_rank->u.col(c);
      rx -= (low_rank->sigma[c] * u.dot(dx)) * u;
    }
  }
  ry.setZero();
  jacobian->ApplyBoth(dx, y, ry, rx);
  if (products != nullptr) products->jacobian_dx = ry;
  ry = rhs.tail(m) + d.cwiseProduct(y) - ry;

  if (!pinned.empty()) {
    for (Index j = 0; j < n; ++j) {
      if (pinned[j]) rx[j] = rhs[j] - dx[j];
    }
  }
  for (Index i = 0; i < m; ++i) {
    if (kinds[i] == RowKind::kInactive) ry[i] = rhs[n + i] - y[i];
  }
}

FactorStatus ClassifyInertia(const Inertia& inertia, Index num_steps,
                             Index num_rows) {
  if (inertia.positive + inertia.negative + inertia.zero !=
      num_steps + num_rows) {
    return FactorStatus::kFailed;
  }
  if (inertia.negative > num_rows) return FactorStatus::kWrongInertia;
  if (inertia.zero > 0 || inertia.negative < num_rows) {
    return FactorStatus::kSingular;
  }
  return FactorStatus::kOk;
}

FactorResult KktSolver::Factor(const KktSystem& system) {
  eigen_assert(system.diagonal.size() == system.num_steps());
  eigen_assert(system.d.size() == system.num_rows());
  eigen_assert(static_cast<Index>(system.kinds.size()) == system.num_rows());
  system_ = &system;
  ++num_factorizations_;
  tried_to_improve_ = false;
  return DoFactor(system);
}

SolveQuality KktSolver::Solve(const Eigen::Ref<const Eigen::MatrixXd>& rhs,
                              Eigen::Ref<Eigen::MatrixXd> solution,
                              KktProducts* products) {
  eigen_assert(system_ != nullptr && "Factor() comes first");
  const KktSystem& system = *system_;
  const Index n = system.num_steps();
  const Index m = system.num_rows();
  eigen_assert(rhs.rows() == n + m && solution.rows() == n + m);
  eigen_assert(rhs.cols() == solution.cols());
  eigen_assert(products == nullptr || rhs.cols() == 1);
  residual_.resize(n + m, rhs.cols());
  trial_.resize(n + m, rhs.cols());
  trial_residual_.resize(n + m, rhs.cols());
  before_improving_.resize(n + m, rhs.cols());

  const auto for_each_given = [&](const auto& visit) {
    for (Index j = 0; j < n; ++j) {
      if (system.is_pinned(j)) visit(j);
    }
    for (Index i = 0; i < m; ++i) {
      if (system.kinds[i] == RowKind::kInactive) visit(n + i);
    }
  };
  // Sets the residual of `v` and returns its relative size.
  const auto evaluate = [&](const auto& v, Eigen::MatrixXd& residual,
                            KktProducts* products_of_v) {
    double error = 0.0;
    for (Index c = 0; c < rhs.cols(); ++c) {
      system.Residual(rhs.col(c), v.col(c), residual.col(c), products_of_v);
      error = std::max(
          error, RelativeError(system, rhs.col(c), v.col(c), residual.col(c)));
    }
    return error;
  };

  // Start from the entries that are given, so that the rest has zeros there.
  solution.setZero();
  bool any_given = false;
  for_each_given([&](Index i) {
    solution.row(i) = rhs.row(i);
    any_given = any_given || !rhs.row(i).isZero(0.0);
  });
  SolveQuality quality;
  if (any_given) {
    evaluate(solution, residual_, nullptr);
  } else {
    residual_ = rhs;
  }
  quality.error = kInfinity;
  if (products != nullptr) {
    products->hessian_dx.setZero(n);
    products->jacobian_dx.setZero(m);
  }
  if (n + m == 0) return {.refinements = 0, .error = 0.0, .accurate = true};

  for (int pass = 0; pass <= refinement_.max_refinements; ++pass) {
    trial_ = residual_;
    for_each_given([&](Index i) { trial_.row(i).setZero(); });
    SolveFactored(trial_);
    ++num_solves_;
    for_each_given([&](Index i) { trial_.row(i).setZero(); });
    trial_ += solution;
    const double error =
        evaluate(trial_, trial_residual_,
                 products != nullptr ? &trial_products_ : nullptr);
    if (pass > 0) ++quality.refinements;
    const bool stalled = !(error < 0.5 * quality.error);
    if (pass == 0 || error < quality.error) {
      solution = trial_;
      residual_.swap(trial_residual_);
      if (products != nullptr) std::swap(*products, trial_products_);
      quality.error = error;
    }
    if (quality.error <= refinement_.tolerance || stalled) break;
  }
  quality.accurate = quality.error <= refinement_.tolerance;
  if (!quality.accurate && !tried_to_improve_) {
    tried_to_improve_ = true;
    if (ImproveFactors(system)) {
      ++num_factorizations_;
      before_improving_ = solution;
      const SolveQuality second = Solve(rhs, solution, products);
      if (second.error <= quality.error) return second;
      // The next solve must not get the worse factors either.
      DoFactor(system);
      ++num_factorizations_;
      solution = before_improving_;
      if (products != nullptr) evaluate(solution, residual_, products);
    }
  }
  return quality;
}

}  // namespace slop
