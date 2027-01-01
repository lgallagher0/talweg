#include "slop/qp/nonconvex_qp.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "Eigen/Cholesky"
#include "Eigen/Eigenvalues"
#include "Eigen/QR"
#include "slop/qp/backends.h"

namespace slop {
namespace {

// Relative to the size of the Hessian, eigenvalues below this are zero.
constexpr double kZeroCurvature = 1e-10;
// Unit normals whose part outside the span of others is smaller depend on them.
constexpr double kDependent = 1e-8;
// Instead of NonconvexQpOptions::min_curvature, if that led to failure.
constexpr double kStrongCurvature = 1e-1;

// Whether a matrix is safely positive definite, judging each pivot by its own
// diagonal entry so that the scales of the variables do not matter.
bool IsPositive(const Eigen::LLT<Eigen::MatrixXd>& llt,
                const Eigen::MatrixXd& matrix) {
  if (llt.info() != Eigen::Success) return false;
  for (Index i = 0; i < matrix.rows(); ++i) {
    const double pivot = llt.matrixLLT()(i, i);
    if (!(pivot * pivot > kZeroCurvature * matrix(i, i))) return false;
  }
  return true;
}

double MaxAbs(const Eigen::Ref<const Eigen::MatrixXd>& m) {
  return m.size() == 0 ? 0.0 : m.cwiseAbs().maxCoeff();
}

bool IsZeroFeasible(const QpProblem& qp) {
  for (Index i = 0; i < qp.row_lower.size(); ++i) {
    if (!qp.is_soft(i) && (qp.row_lower[i] > 0.0 || qp.row_upper[i] < 0.0)) {
      return false;
    }
  }
  return (qp.lower.array() <= 0.0).all() && (qp.upper.array() >= 0.0).all();
}

}  // namespace

// Works on dense matrices, by the null-space method. Finds directions of
// negative curvature.
class NonconvexQp::DenseStep final : public EqualityStep {
 public:
  // The matrices must outlive this. `scale` is the size of the Hessian.
  void Load(const Eigen::MatrixXd& hessian, const Eigen::MatrixXd& rows,
            double scale, double tolerance) {
    hessian_ = &hessian;
    rows_ = &rows;
    scale_ = scale;
    multiplier_tolerance_ = tolerance;
  }

  Direction Compute(const WorkingSet& set, const Eigen::VectorXd& d,
                    Eigen::VectorXd* p, Eigen::VectorXd* y,
                    Eigen::VectorXd* z) override {
    const QpProblem& qp = *set.qp;
    const Index n = set.n;
    const Index m = set.m;
    free_.clear();
    active_rows_.clear();
    p->setZero(n);
    for (Index j = 0; j < n; ++j) {
      if (set.side[j] == 0) {
        free_.push_back(j);
      } else {
        (*p)[j] = set.bound(j) - d[j];
      }
    }
    for (Index i = 0; i < m; ++i) {
      if (set.side[n + i] != 0) active_rows_.push_back(i);
    }
    const Index nf = static_cast<Index>(free_.size());
    const Index k = static_cast<Index>(active_rows_.size());
    if (k > nf) return Direction::kFailed;

    // The gradient at d, with the violated rows.
    gradient_ = *hessian_ * d + qp.gradient;
    for (Index i = 0; i < m; ++i) {
      if (set.violated[i] != 0) {
        gradient_ += set.violated[i] * qp.row_weight[i] * rows_->col(i);
      }
    }
    Eigen::VectorXd slope = gradient_ + *hessian_ * (*p);
    Eigen::VectorXd rhs(k);
    Eigen::MatrixXd normals(nf, k);
    for (Index a = 0; a < k; ++a) {
      const Index i = active_rows_[a];
      const double norm = set.norms[n + i];
      normals.col(a) = rows_->col(i)(free_) / norm;
      rhs[a] = (set.bound(n + i) - rows_->col(i).dot(d + (*p))) / norm;
    }
    Eigen::VectorXd step = Eigen::VectorXd::Zero(nf);  // Of free variables.
    Eigen::MatrixXd q = Eigen::MatrixXd::Identity(nf, nf);
    Eigen::MatrixXd r;
    if (k > 0) {
      const Eigen::HouseholderQR<Eigen::MatrixXd> qr(normals);
      q = qr.householderQ() * q;
      r = qr.matrixQR().topRows(k);
      if (!(r.diagonal().cwiseAbs().minCoeff() > 1e-2 * kDependent)) {
        return Direction::kFailed;
      }
      step = q.leftCols(k) *
             r.triangularView<Eigen::Upper>().transpose().solve(rhs);
    }
    bool is_ray = false;
    if (nf > k) {
      const auto null_space = q.rightCols(nf - k);
      const Eigen::MatrixXd h_free = (*hessian_)(free_, free_);
      const Eigen::MatrixXd reduced =
          null_space.transpose() * h_free * null_space;
      const Eigen::VectorXd fall =
          -null_space.transpose() * (slope(free_) + h_free * step);
      const double zero = kZeroCurvature * scale_;
      const Eigen::LLT<Eigen::MatrixXd> llt(reduced);
      if (IsPositive(llt, reduced)) {
        step += null_space * llt.solve(fall);
      } else {
        // Eigenvalues are in ascending order.
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(reduced);
        const Eigen::VectorXd& values = eigen.eigenvalues();
        Eigen::VectorXd along = eigen.eigenvectors().transpose() * fall;
        for (Index i = 0; i < values.size() && values[i] <= zero; ++i) {
          if (values[i] >= -zero &&
              std::abs(along[i]) <= multiplier_tolerance_) {
            continue;
          }
          is_ray = true;
          step = (along[i] < 0.0 ? -1.0 : 1.0) * null_space *
                 eigen.eigenvectors().col(i);
          break;
        }
        if (!is_ray) {
          for (Index i = 0; i < values.size(); ++i) {
            along[i] = values[i] > zero ? along[i] / values[i] : 0.0;
          }
          step += null_space * (eigen.eigenvectors() * along);
        }
      }
    }
    if (is_ray) p->setZero();
    for (Index a = 0; a < nf; ++a) (*p)[free_[a]] = step[a];
    if (!p->allFinite()) return Direction::kFailed;
    if (is_ray) return Direction::kRay;

    // Multipliers: normals * y = -slope on the free variables.
    y->setZero(m);
    z->setZero(n);
    slope = gradient_ + *hessian_ * (*p);
    if (k > 0) {
      const Eigen::VectorXd scaled = r.triangularView<Eigen::Upper>().solve(
          -q.leftCols(k).transpose() * slope(free_));
      for (Index a = 0; a < k; ++a) {
        const Index i = active_rows_[a];
        (*y)[i] = scaled[a] / set.norms[n + i];
        slope += (*y)[i] * rows_->col(i);
      }
    }
    for (Index j = 0; j < n; ++j) {
      if (set.side[j] != 0) (*z)[j] = -slope[j];
    }
    for (Index i = 0; i < m; ++i) {
      if (set.violated[i] != 0) (*y)[i] = set.violated[i] * qp.row_weight[i];
    }
    return Direction::kNewton;
  }

 private:
  const Eigen::MatrixXd* hessian_ = nullptr;
  const Eigen::MatrixXd* rows_ = nullptr;  // By column.
  double scale_ = 1.0;
  double multiplier_tolerance_ = 0.0;
  Eigen::VectorXd gradient_;
  std::vector<Index> free_;
  std::vector<Index> active_rows_;
};

NonconvexQp::NonconvexQp(std::unique_ptr<QpBackend> convex,
                         std::unique_ptr<QpBackend> fallback,
                         const NonconvexQpOptions& options)
    : convex_(std::move(convex)),
      fallback_(std::move(fallback)),
      options_(options) {}

NonconvexQp::~NonconvexQp() = default;

absl::Status NonconvexQp::Setup(const QpProblem& qp) {
  const Index n = qp.a->cols();
  step_ = std::make_unique<DenseStep>();
  active_set_ = std::make_unique<ActiveSet>(n, qp.a->rows(), step_.get());
  convex_hessian_ = StoredMatrix::Dense(n, n, /*symmetric=*/true);
  convex_problem_ = qp;
  convex_problem_.hessian =
      options_.starts_with_lp ? nullptr : &convex_hessian_;
  convex_problem_.diagonal.setZero(n);
  if (absl::Status status = convex_->Setup(convex_problem_); !status.ok()) {
    return status;
  }
  return fallback_ == nullptr ? absl::OkStatus()
                              : fallback_->Setup(convex_problem_);
}

void NonconvexQp::Load(const QpProblem& qp) {
  const Index n = qp.a->cols();
  hessian_.setZero(n, n);
  if (qp.hessian != nullptr) hessian_ = qp.hessian->ToDense();
  hessian_.diagonal() += qp.diagonal;
  rows_ = qp.a->ToDense().transpose();
  scale_ = std::max({MaxAbs(hessian_), 1e-3 * MaxAbs(qp.gradient), 1e-8});
  is_convex_ = IsPositive(Eigen::LLT<Eigen::MatrixXd>(hessian_), hessian_);
}

void NonconvexQp::Convexify(const QpProblem& qp, double min_curvature) {
  const Index n = qp.a->cols();
  added_.setZero(n, n);
  center_.setZero(n);
  if (options_.starts_with_lp) return;
  if (is_convex_) {
    convex_hessian_.dense() = hessian_;
    return;
  }
  // In units of the typical sizes, which the added curvature depends on.
  Eigen::VectorXd units = qp.step_size;
  if (units.size() == 0) units.setOnes(n);
  const Eigen::MatrixXd hessian =
      units.asDiagonal() * hessian_ * units.asDiagonal();
  const double size = std::max(
      {MaxAbs(hessian), 1e-3 * MaxAbs(qp.gradient.cwiseProduct(units)), 1e-8});
  Eigen::MatrixXd normals;
  Eigen::VectorXd values;
  active_set_->Normals(&normals, &values);
  normals = units.asDiagonal() * normals;
  const Index k = normals.cols();
  Eigen::MatrixXd q = Eigen::MatrixXd::Identity(n, n);
  if (k > 0) {
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(normals);
    q = qr.householderQ() * q;
    const Eigen::MatrixXd r = qr.matrixQR().topRows(k);
    center_ = q.leftCols(k) *
              r.triangularView<Eigen::Upper>().transpose().solve(values);
    if (!center_.allFinite()) center_.setZero();
  }
  const double least = min_curvature * size;
  Eigen::MatrixXd inverse_root;  // Times its transpose: (Z' (H + E) Z)^-1.
  if (k < n) {
    const auto z = q.rightCols(n - k);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(z.transpose() *
                                                               hessian * z);
    const Eigen::VectorXd more =
        (least - eigen.eigenvalues().array()).cwiseMax(0.0);
    shift_ = more.maxCoeff();
    const Eigen::MatrixXd v = z * eigen.eigenvectors();
    added_ = v * more.asDiagonal() * v.transpose();
    const Eigen::VectorXd scale =
        (eigen.eigenvalues() + more).cwiseSqrt().cwiseInverse();
    inverse_root = v * scale.asDiagonal();
  }
  if (k > 0) {
    // What the Schur complement of the first part lacks to be positive.
    const auto y = q.leftCols(k);
    Eigen::MatrixXd schur = y.transpose() * hessian * y;
    if (k < n) {
      const Eigen::MatrixXd coupling = y.transpose() * hessian * inverse_root;
      schur -= coupling * coupling.transpose();
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(
        schur, Eigen::EigenvaluesOnly);
    const double more = std::max(0.0, 1e-2 * size - eigen.eigenvalues()[0]);
    added_ += more * y * y.transpose();
  }
  center_.array() *= units.array();
  added_.array() /= (units * units.transpose()).array();
  convex_hessian_.dense() = hessian_ + added_;
}

bool NonconvexQp::SolveConvex(const QpProblem& qp, double tolerance,
                              QpResult* result) {
  convex_problem_.a = qp.a;
  convex_problem_.gradient = qp.gradient - added_ * center_;
  convex_problem_.row_lower = qp.row_lower;
  convex_problem_.row_upper = qp.row_upper;
  convex_problem_.row_weight = qp.row_weight;
  convex_problem_.lower = qp.lower;
  convex_problem_.upper = qp.upper;
  convex_problem_.same_matrices = false;
  convex_problem_.deadline = qp.deadline;
  // DAQP needs independent equalities, while PIQP copes.
  for (const Index i : redundant_) {
    convex_problem_.row_lower[i] = -kInfinity;
    convex_problem_.row_upper[i] = kInfinity;
  }
  const auto is_usable = [&](const QpResult& r) {
    // Any feasible point will do as a start for the active-set method.
    return (r.status == QpStatus::kSolved ||
            (r.status == QpStatus::kIterationLimit &&
             options_.equality_step)) &&
           CheckQp(convex_problem_, r).primal <= kUsableQpError;
  };
  convex_->Solve(convex_problem_, tolerance, nullptr, result);
  AcceptUsable(convex_problem_, result);
  // DAQP sometimes finds a QP infeasible when many constraints meet in the only
  // feasible point, so that verdict needs a second opinion as well.
  if (!is_usable(*result) && fallback_ != nullptr && !qp.is_late()) {
    QpResult other;
    fallback_->Solve(convex_problem_, tolerance, nullptr, &other);
    AcceptUsable(convex_problem_, &other);
    if (other.status == QpStatus::kInfeasible || is_usable(other)) {
      *result = std::move(other);
    }
  }
  if (!is_usable(*result)) {
    if (result->status == QpStatus::kSolved) result->status = QpStatus::kFailed;
    return false;
  }
  Eigen::VectorXd values = rows_.transpose() * result->d;
  for (const Index i : redundant_) {
    if (std::abs(values[i] - qp.row_lower[i]) >
        kConsistentEqualities * std::max(1.0, std::abs(values[i]))) {
      result->status = QpStatus::kInfeasible;
      return false;
    }
  }
  return true;
}

void NonconvexQp::Solve(const QpProblem& qp, double tolerance,
                        const QpResult* warm_start, QpResult* result) {
  if (!qp.same_matrices || hessian_.size() == 0) Load(qp);
  used_convex_ = false;
  active_set_steps_ = 0;
  shift_ = 0.0;
  const int limit = 50 + 5 * static_cast<int>(qp.a->cols() + qp.a->rows());
  step_->Load(hessian_, rows_, scale_,
              std::min(1e-7, tolerance * (1.0 + MaxAbs(qp.gradient))));
  active_set_->Load(qp, tolerance);
  if (!qp.same_matrices || !knows_redundant_) {
    active_set_->GuessEqualities();
    redundant_.clear();
    for (Index i = 0; i < qp.a->rows(); ++i) {
      if (active_set_->IsRedundant(i)) redundant_.push_back(i);
    }
    knows_redundant_ = true;
  }
  // A local solution can be worse than no step at all. Steps from feasible
  // points have to go downhill, so then the search starts from zero.
  const bool must_descend = !is_convex_ && IsZeroFeasible(qp);
  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(qp.a->cols());
  const auto is_uphill = [&](const QpResult& r) {
    if (!must_descend || r.status == QpStatus::kUnbounded) return false;
    const double change = QpObjective(qp, r.d) - QpObjective(qp, zero);
    // The Hessian's part taken out, what is left bounds the slope at zero.
    const double curvature = r.d.dot(hessian_ * r.d);
    return change >= 0.0 ||
           (options_.needs_descent && change - 0.5 * curvature >= 0.0);
  };
  if (warm_start != nullptr && warm_start->d.size() == qp.a->cols()) {
    active_set_->Guess(*warm_start, /*prune=*/true);
    if (options_.equality_step && active_set_->TryDirectly(result) &&
        !is_uphill(*result)) {
      result->iterations = 1;
      return;
    }
  } else {
    active_set_->GuessEqualities();
  }
  used_convex_ = true;
  QpResult found;
  Convexify(qp, options_.min_curvature);
  bool is_usable = SolveConvex(qp, tolerance, &found);
  if (!is_usable && !is_convex_ && !qp.is_late()) {
    // With little curvature the minimum without constraints is far away, which
    // is hard on the convex solvers.
    active_set_->GuessEqualities();
    Convexify(qp, kStrongCurvature);
    is_usable = SolveConvex(qp, tolerance, &found);
  }
  if (is_usable && options_.equality_step) {
    active_set_->Guess(found, /*prune=*/true);
    QpResult exact = found;
    const QpStatus status = active_set_->Run(limit, &exact, &active_set_steps_);
    if (status == QpStatus::kUnbounded && !options_.needs_descent) {
      found.status = status;
    } else if (status == QpStatus::kSolved &&
               CheckQp(qp, exact).primal <= kUsableQpError &&
               !(options_.needs_descent && is_uphill(exact))) {
      exact.iterations = found.iterations + active_set_steps_;
      found = std::move(exact);
    }
    if (is_uphill(found) && !options_.needs_descent) {
      QpResult other{
          .d = zero, .y = Eigen::VectorXd::Zero(qp.a->rows()), .z = zero};
      int steps = 0;
      active_set_->Guess(other, /*prune=*/true);
      if (active_set_->Run(limit, &other, &steps) == QpStatus::kSolved &&
          CheckQp(qp, other).primal <= kUsableQpError) {
        other.iterations = found.iterations + steps;
        found = std::move(other);
      }
      active_set_steps_ += steps;
    }
  }
  *result = std::move(found);
  if (qp.is_late()) result->status = QpStatus::kTimeLimit;
}

std::unique_ptr<NonconvexQp> MakeNonconvexQp(
    const NonconvexQpOptions& options) {
  return std::make_unique<NonconvexQp>(MakeDaqp(), MakePiqp(), options);
}

}  // namespace slop
