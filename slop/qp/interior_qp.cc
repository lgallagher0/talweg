// A primal-dual interior-point method for convex QPs, around any KktSolver:
// Mehrotra's predictor and corrector, with two right-hand sides for each
// factorization.
//
// Every row gets a slack s and every soft row two elastic variables p and n:
//
//   minimize   1/2 d' H d + gradient' d + weight' (p + n)
//   subject to A d - s - p + n = 0,  lower <= d <= upper,
//              row_lower <= s <= row_upper,  0 <= p, n
//
// All of them are treated alike, as one vector v = [d; s; p; n] with bounds.
// A bound has a gap t > 0 to v and a multiplier z > 0. Only d and the rows
// reach the linear solver. The others have no curvature but that of their
// bounds, z / t, so their inverse makes up the D of the rows.
//
// The unit of a hard row does not matter. All that is not invariant (the start,
// the smallest curvature and D, the stopping test) acts as if the row were
// divided by its largest entry. Units of soft rows are left alone: their
// weights are often equal, and would not be after a division.

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>

#include "slop/qp/backends.h"

namespace slop {
namespace {

using Vector = Eigen::VectorXd;

class InteriorQp final : public QpBackend {
 public:
  InteriorQp(std::unique_ptr<KktSolver> solver, double min_curvature)
      : solver_(std::move(solver)), min_curvature_(min_curvature) {}

  absl::Status Setup(const QpProblem& qp) override {
    n_ = qp.a->cols();
    m_ = qp.a->rows();
    kkt_.hessian = qp.hessian;
    kkt_.jacobian = qp.a;
    kkt_.Reset();
    kkt_.pinned.assign(n_, 0);
    return solver_->Analyze(kkt_);
  }

  // Starts cold: starting from the last solution saved nothing on recorded
  // sequences.
  void Solve(const QpProblem& qp, double tolerance, const QpResult*,
             QpResult* result) override {
    Load(qp);
    Start(qp);
    result->status = QpStatus::kIterationLimit;
    int k = 0;
    for (; k < kMaxIterations; ++k) {
      Residuals(qp);
      const double error =
          std::max({ScaledDual(),
                    (scale_ * rows_.array()).matrix().lpNorm<Eigen::Infinity>(),
                    Products()});
      if (error <= tolerance) {
        result->status = QpStatus::kSolved;
        break;
      }
      if (qp.is_late()) {
        result->status = QpStatus::kTimeLimit;
        break;
      }
      if (IsInfeasible(qp, y_)) {
        result->status = QpStatus::kInfeasible;
        break;
      }
      if (!Factor()) {
        result->status = QpStatus::kFailed;
        break;
      }
      // Where would the step without a barrier lead?
      lower_.target.setZero();
      upper_.target.setZero();
      ComputeStep();
      // Contradicting equalities give a huge step along the proof.
      if (IsInfeasible(qp, dy_)) {
        result->status = QpStatus::kInfeasible;
        break;
      }
      const double mu = Mu(0.0);
      const double after = Mu(StepLength());
      const double sigma = mu > 0.0 ? std::pow(after / mu, 3) : 0.0;
      for (Side* side : {&lower_, &upper_}) {
        // Far below the tolerance, z / t would multiply roundoff.
        side->target =
            std::max(sigma * mu, 0.1 * tolerance) - side->dt * side->dz;
      }
      ComputeStep();
      const double alpha = std::min(1.0, 0.995 * StepLength());
      if (!(alpha > 1e-12)) {
        result->status = QpStatus::kFailed;
        break;
      }
      v_ += alpha * dv_;
      y_ += alpha * dy_;
      for (Side* side : {&lower_, &upper_}) {
        side->t += alpha * side->dt;
        side->z += alpha * side->dz;
      }
    }
    result->iterations = k;
    result->d = v_.head(n_);
    result->y = y_.matrix();
    result->z = (upper_.z - lower_.z).head(n_).matrix();
    for (Index j = 0; j < n_; ++j) {  // From the stationarity of d.
      if (is_fixed_[j]) result->z[j] = -fixed_dual_[j];
    }
  }

 private:
  static constexpr int kMaxIterations = 100;
  static constexpr double kMinD = 1e-8;

  double MinD(Index i) const { return kMinD / (scale_[i] * scale_[i]); }

  // One kind of bound: t = v - lower, or t = upper - v. Without a bound, t = 1
  // and z = 0 forever. Steps keep the equation, because it is linear.
  struct Side {
    Eigen::ArrayXd bound, has, t, z, dt, dz, target;
    void Resize(Index n) {
      for (auto* a : {&bound, &has, &t, &z, &dt, &dz, &target}) {
        a->setZero(n);
      }
    }
  };

  void Load(const QpProblem& qp) {
    blocks_ = qp.row_weight.size() > 0 ? 3 : 1;
    const Index size = n_ + blocks_ * m_;
    lower_.Resize(size);
    upper_.Resize(size);
    cost_.setZero(size);
    cost_.head(n_) = qp.gradient.array();
    lower_.bound.head(n_ + m_) << qp.lower, qp.row_lower;
    upper_.bound.setConstant(kInfinity);
    upper_.bound.head(n_ + m_) << qp.upper, qp.row_upper;
    is_free_.resize(m_);
    for (Index i = 0; i < m_; ++i) {
      is_free_[i] = std::isinf(qp.row_lower[i]) && std::isinf(qp.row_upper[i]);
      for (Index j = n_ + m_ + i; j < size; j += m_) {
        if (qp.is_soft(i) && !is_free_[i]) {
          cost_[j] = qp.row_weight[i];
        } else {
          upper_.bound[j] = 0.0;
        }
      }
    }
    is_fixed_ = lower_.bound == upper_.bound;
    for (Index i = 0; i < m_; ++i) {
      const bool is_exact = is_fixed_[n_ + i] && !qp.is_soft(i) && !is_free_[i];
      kkt_.kinds[i] = is_free_[i] ? RowKind::kInactive
                      : is_exact  ? RowKind::kExact
                                  : RowKind::kRegularized;
    }
    lower_.has = (lower_.bound.isFinite() && !is_fixed_).cast<double>();
    upper_.has = (upper_.bound.isFinite() && !is_fixed_).cast<double>();
    lower_.bound = lower_.bound.isFinite().select(lower_.bound, 0.0);
    upper_.bound = upper_.bound.isFinite().select(upper_.bound, 0.0);
    num_bounds_ = lower_.has.sum() + upper_.has.sum();
    for (Index j = 0; j < n_; ++j) kkt_.pinned[j] = is_fixed_[j];
    kkt_.hessian = qp.hessian;
    kkt_.jacobian = qp.a;
    kkt_.same_rows = false;
    scale_.setZero(m_);
    ForEachEntry(*qp.a, [&](Index i, Index, double value) {
      if (!qp.is_soft(i)) scale_[i] = std::max(scale_[i], std::abs(value));
    });
    scale_ = (scale_ > 0.0).select(1.0 / scale_, 1.0);
  }

  // d = 0, moved into its bounds; every other variable moved into its own.
  void Start(const QpProblem& qp) {
    v_.setZero(cost_.size());
    y_.setZero(m_);
    const auto enter = [&](Index begin, Index end) {
      for (Index j = begin; j < end; ++j) {
        const double lo =
            is_fixed_[j] || lower_.has[j] > 0.0 ? lower_.bound[j] : -kInfinity;
        const double hi =
            is_fixed_[j] || upper_.has[j] > 0.0 ? upper_.bound[j] : kInfinity;
        const double unit = j < n_ ? 1.0 : 1.0 / scale_[(j - n_) % m_];
        const double margin = std::min(unit, 0.25 * (hi - lo));
        v_[j] = std::min(std::max(v_[j], lo + margin), hi - margin);
      }
    };
    enter(0, n_);
    rows_.setZero(m_);
    qp.a->MultiplyAdd(1.0, v_.head(n_).matrix(), rows_);
    v_.segment(n_, m_) = rows_.array();
    enter(n_, v_.size());
    lower_.t = (lower_.has > 0.0).select(v_ - lower_.bound, 1.0);
    upper_.t = (upper_.has > 0.0).select(upper_.bound - v_, 1.0);
    lower_.z = lower_.has / lower_.t;
    upper_.z = upper_.has / upper_.t;
  }

  // dual = gradient of the Lagrangian; rows = A d - s - p + n.
  void Residuals(const QpProblem& qp) {
    dual_ = cost_.matrix();
    const auto d = v_.head(n_).matrix();
    dual_.head(n_) += qp.diagonal.cwiseProduct(d);
    if (qp.hessian != nullptr) {
      qp.hessian->MultiplyAdd(1.0, d, dual_.head(n_));
    }
    qp.a->TransposeMultiplyAdd(1.0, y_.matrix(), dual_.head(n_));
    for (int k = 0; k < blocks_; ++k) {
      dual_.segment(n_ + k * m_, m_) += kSign[k] * y_.matrix();
    }
    dual_ += (upper_.z - lower_.z).matrix();
    diagonal_ = &qp.diagonal;
    rows_.setZero(m_);
    qp.a->MultiplyAdd(1.0, d, rows_);
    for (int k = 0; k < blocks_; ++k) {
      rows_ += kSign[k] * v_.segment(n_ + k * m_, m_).matrix();
    }
    fixed_dual_ = dual_;
    for (Index j = 0; j < dual_.size(); ++j) {
      if (is_fixed_[j]) dual_[j] = 0.0;
    }
    for (Index i = 0; i < m_; ++i) {
      if (is_free_[i]) rows_[i] = dual_[n_ + i] = 0.0;
    }
  }

  // As if hard rows were divided by their largest entry.
  double ScaledDual() const {
    double largest = dual_.head(n_).lpNorm<Eigen::Infinity>();
    for (Index j = n_; j < dual_.size(); ++j) {
      largest = std::max(largest, std::abs(dual_[j]) / scale_[(j - n_) % m_]);
    }
    return largest;
  }

  double Products() const {
    return std::max((lower_.t * lower_.z).maxCoeff(),
                    (upper_.t * upper_.z).maxCoeff());
  }

  // Proof by the multipliers of hard rows: if y' A d, over the box of d, is
  // always larger than y' s, over the bounds of s, no d fulfills A d = s.
  bool IsInfeasible(const QpProblem& qp, const Eigen::ArrayXd& by) {
    double least = 0.0;
    double size = 0.0;
    Vector& y = proof_;
    y = by.matrix();
    for (Index i = 0; i < m_; ++i) {
      const double s = y[i] > 0.0 ? qp.row_upper[i] : qp.row_lower[i];
      if (qp.is_soft(i) || std::isinf(s)) y[i] = 0.0;
      if (y[i] == 0.0) continue;
      least -= y[i] * s;
      size += std::abs(y[i] * s);
    }
    const double largest = m_ > 0 ? y.lpNorm<Eigen::Infinity>() : 0.0;
    Vector& a = combined_row_;
    a.setZero(n_);
    qp.a->TransposeMultiplyAdd(1.0, y, a);
    for (Index j = 0; j < n_; ++j) {
      if (a[j] == 0.0) continue;
      const double bound = a[j] > 0.0 ? qp.lower[j] : qp.upper[j];
      if (std::isinf(bound)) {
        if (std::abs(a[j]) > 1e-8 * largest) return false;
        continue;  // Roundoff.
      }
      const double term = a[j] * bound;
      least += term;
      size += std::abs(term);
    }
    return least > 1e-8 * size && size > 0.0;
  }

  // Both terms pull towards the current point, so they slow the last steps a
  // little but do not move the solution:
  // - Curvature of slacks and elastic variables keeps D below its inverse. Next
  //   to a bound with a curvature of 1e10, a D of 1e7 is already too much for
  //   Riccati in double precision. Without it, violated soft rows failed.
  // - D of rows chooses the smallest change of the multipliers, which are not
  //   unique if rows are dependent, nor bounded if nothing is strictly inside.
  bool Factor() {
    curvature_ = lower_.z / lower_.t + upper_.z / upper_.t;
    for (int k = 0; k < blocks_; ++k) {
      curvature_.segment(n_ + k * m_, m_) += min_curvature_ * scale_.square();
    }
    kkt_.diagonal = *diagonal_ + curvature_.head(n_).matrix();
    FactorStatus status = FactorRows();
    if (status == FactorStatus::kSingular) {
      for (RowKind& kind : kkt_.kinds) {
        if (kind == RowKind::kExact) kind = RowKind::kRegularized;
      }
      kkt_.same_rows = false;
      status = FactorRows();
    }
    return status == FactorStatus::kOk;
  }

  FactorStatus FactorRows() {
    for (Index i = 0; i < m_; ++i) {
      kkt_.d[i] = 0.0;
      if (kkt_.kinds[i] != RowKind::kRegularized) continue;
      kkt_.d[i] = MinD(i);
      for (Index j = n_ + i; j < v_.size(); j += m_) {
        if (!is_fixed_[j]) kkt_.d[i] += 1.0 / curvature_[j];
      }
    }
    const FactorStatus status = solver_->Factor(kkt_).status;
    kkt_.same_rows = true;  // From one iteration to the next.
    return status;
  }

  // Newton's step towards t * z = target, for all bounds.
  void ComputeStep() {
    // What is left of the bounds once dt and dz are eliminated.
    force_ = lower_.has * lower_.target / lower_.t - lower_.z -
             upper_.has * upper_.target / upper_.t + upper_.z - dual_.array();
    rhs_.resize(n_ + m_);
    rhs_.head(n_) = is_fixed_.head(n_).select(0.0, force_.head(n_)).matrix();
    for (Index i = 0; i < m_; ++i) {
      double r = -rows_[i];
      for (int k = 0; k < blocks_; ++k) {
        const Index j = n_ + k * m_ + i;
        if (!is_fixed_[j] && !is_free_[i])
          r -= kSign[k] * force_[j] / curvature_[j];
      }
      rhs_[n_ + i] = is_free_[i] ? -y_[i] : r;
    }
    solution_.resize(n_ + m_);
    solver_->Solve(rhs_, solution_, &products_);
    dv_.setZero(v_.size());
    dv_.head(n_) = solution_.head(n_).array();
    dy_ = solution_.tail(m_).array();
    for (Index i = 0; i < m_; ++i) {
      if (is_free_[i]) continue;
      // Dividing by a small curvature blows up roundoff. That variable takes
      // what is left of the row instead, which leaves an error of `curvature_`
      // times the change in its stationarity.
      double left = rows_[i] + products_.jacobian_dx[i];
      if (kkt_.kinds[i] == RowKind::kRegularized) left -= MinD(i) * dy_[i];
      int last = -1;
      for (int k = 0; k < blocks_; ++k) {
        const Index j = n_ + k * m_ + i;
        if (is_fixed_[j]) continue;
        dv_[j] = (force_[j] - kSign[k] * dy_[i]) / curvature_[j];
        left += kSign[k] * dv_[j];
        if (last < 0 || curvature_[j] < curvature_[n_ + last * m_ + i]) {
          last = k;
        }
      }
      if (last < 0) continue;
      const Index j = n_ + last * m_ + i;
      if (curvature_[j] < scale_[i] * scale_[i]) dv_[j] -= kSign[last] * left;
    }
    lower_.dt = lower_.has * dv_;
    upper_.dt = -upper_.has * dv_;
    for (Side* side : {&lower_, &upper_}) {
      side->dz = side->has *
                 (side->target - side->t * side->z - side->z * side->dt) /
                 side->t;
    }
  }

  // The longest step that keeps every t and z positive, at most 1.
  double StepLength() const {
    double alpha = 1.0;
    for (const Side* side : {&lower_, &upper_}) {
      for (Index j = 0; j < side->t.size(); ++j) {
        if (side->has[j] == 0.0) continue;
        if (side->dt[j] < 0.0)
          alpha = std::min(alpha, -side->t[j] / side->dt[j]);
        if (side->dz[j] < 0.0)
          alpha = std::min(alpha, -side->z[j] / side->dz[j]);
      }
    }
    return alpha;
  }

  // The mean product after a step.
  double Mu(double alpha) const {
    if (num_bounds_ == 0.0) return 0.0;
    double sum = 0.0;
    for (const Side* side : {&lower_, &upper_}) {
      sum += (side->has * (side->t + alpha * side->dt) *
              (side->z + alpha * side->dz))
                 .sum();
    }
    return sum / num_bounds_;
  }

  static constexpr double kSign[3] = {-1.0, -1.0, 1.0};  // Of s, p, n in a row.

  std::unique_ptr<KktSolver> solver_;
  KktSystem kkt_;
  KktProducts products_;
  Index n_ = 0;
  Index m_ = 0;
  int blocks_ = 1;  // Without p and n if no row is soft.
  double num_bounds_ = 0.0;
  double min_curvature_;
  const Vector* diagonal_ = nullptr;
  Eigen::ArrayX<bool> is_fixed_;  // Of v.
  Eigen::ArrayX<bool> is_free_;   // Rows without any bound.
  Eigen::ArrayXd scale_;          // 1 / largest entry of a hard row.
  Side lower_, upper_;
  Eigen::ArrayXd cost_, v_, dv_, y_, dy_, curvature_, force_;
  Vector dual_, fixed_dual_, rows_, rhs_, solution_;
  Vector proof_, combined_row_;
};

}  // namespace

std::unique_ptr<QpBackend> MakeInteriorQp(std::unique_ptr<KktSolver> solver,
                                          double min_curvature) {
  return std::make_unique<InteriorQp>(std::move(solver), min_curvature);
}

}  // namespace slop
