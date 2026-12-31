#include "talweg/qp/active_set.h"

#include <algorithm>
#include <cmath>

namespace talweg {
namespace {

using Direction = EqualityStep::Direction;

// Unit normals whose part outside the span of others is smaller depend on them.
constexpr double kDependent = 1e-8;

double MaxAbs(const Eigen::VectorXd& v) {
  return v.size() == 0 ? 0.0 : v.cwiseAbs().maxCoeff();
}

}  // namespace

Direction KktEqualityStep::Compute(const WorkingSet& set,
                                   const Eigen::VectorXd& d, Eigen::VectorXd* p,
                                   Eigen::VectorXd* y, Eigen::VectorXd* z) {
  const QpProblem& qp = *set.qp;
  system_.hessian = qp.hessian;
  system_.jacobian = qp.a;
  system_.Reset();
  system_.diagonal = qp.diagonal;
  system_.pinned.assign(set.n, 0);
  Eigen::VectorXd slope = qp.gradient + qp.diagonal.cwiseProduct(d);
  if (qp.hessian != nullptr) qp.hessian->MultiplyAdd(1.0, d, slope);
  Eigen::VectorXd values = Eigen::VectorXd::Zero(set.m);
  qp.a->MultiplyAdd(1.0, d, values);
  rhs_.resize(set.n + set.m);
  solution_.resize(set.n + set.m);
  rhs_.head(set.n) = -slope;
  for (Index j = 0; j < set.n; ++j) {
    if (set.side[j] == 0) continue;
    system_.pinned[j] = 1;
    rhs_[j] = set.bound(j) - d[j];
  }
  for (Index i = 0; i < set.m; ++i) {
    const Index c = set.n + i;
    if (set.side[c] != 0) {
      rhs_[c] = set.bound(c) - values[i];
    } else {
      system_.kinds[i] = RowKind::kInactive;
      rhs_[c] = set.violated[i] == 0 ? 0.0 : set.violated[i] * qp.row_weight[i];
    }
  }
  FactorStatus status = solver_->Factor(system_).status;
  if (status == FactorStatus::kSingular) {
    // Dependent constraints, or a direction without curvature.
    system_.dual_regularization = 1e-8;
    status = solver_->Factor(system_).status;
  }
  const double size = std::max(
      {1e-8, qp.hessian == nullptr ? 0.0 : MaxAbs(qp.hessian->values()),
       MaxAbs(qp.diagonal)});
  if (status == FactorStatus::kSingular) {
    system_.diagonal.array() += 1e-8 * size;
    status = solver_->Factor(system_).status;
  }
  const bool is_convex = status == FactorStatus::kOk;
  if (!is_convex) {
    double shift = std::max(1e-4 * size, last_shift_ / 3.0);
    while (status == FactorStatus::kWrongInertia ||
           status == FactorStatus::kSingular) {
      if (!(shift <= 1e4 * size) || qp.is_late()) return Direction::kFailed;
      system_.diagonal = qp.diagonal.array() + shift;
      status = solver_->Factor(system_).status;
      last_shift_ = shift;
      shift *= 8.0;
    }
  }
  if (status != FactorStatus::kOk) return Direction::kFailed;
  solver_->Solve(rhs_, solution_);
  if (!solution_.allFinite()) return Direction::kFailed;
  *p = solution_.head(set.n);
  *y = solution_.tail(set.m);
  slope += qp.diagonal.cwiseProduct(*p);
  if (qp.hessian != nullptr) qp.hessian->MultiplyAdd(1.0, *p, slope);
  qp.a->TransposeMultiplyAdd(1.0, *y, slope);
  z->setZero(set.n);
  for (Index j = 0; j < set.n; ++j) {
    if (set.side[j] != 0) (*z)[j] = -slope[j];
  }
  return is_convex ? Direction::kNewton : Direction::kDown;
}

ActiveSet::ActiveSet(Index n, Index m, EqualityStep* step) : step_(step) {
  set_.n = n;
  set_.m = m;
  set_.side.assign(n + m, 0);
  set_.violated.assign(m, 0);
}

void ActiveSet::Load(const QpProblem& qp, double tolerance) {
  if (!qp.same_matrices || set_.norms.size() == 0) {
    has_rows_ = false;
    set_.norms.setZero(set_.n + set_.m);
    if (qp.a->is_dense()) {
      set_.norms.tail(set_.m) = qp.a->dense().rowwise().norm();
    } else {
      const SparseIndex& index = qp.a->index();
      for (Index j = 0; j < index.cols; ++j) {
        for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
          double& norm = set_.norms[set_.n + index.row[p]];
          norm = std::hypot(norm, qp.a->values()[index.position[p]]);
        }
      }
    }
    set_.norms.head(set_.n).setOnes();
    set_.norms = set_.norms.cwiseMax(1e-300);
  }
  qp_ = &qp;
  set_.qp = &qp;
  tolerance_ = tolerance;
  multiplier_tolerance_ =
      std::min(1e-7, tolerance * (1.0 + MaxAbs(qp.gradient)));
}

Eigen::VectorXd ActiveSet::Rows(const Eigen::VectorXd& v) const {
  Eigen::VectorXd values = Eigen::VectorXd::Zero(set_.m);
  qp_->a->MultiplyAdd(1.0, v, values);
  return values;
}

void ActiveSet::Clip() { d_ = d_.cwiseMax(qp_->lower).cwiseMin(qp_->upper); }

void ActiveSet::Guess(const QpResult& result, bool prune) {
  std::vector<std::pair<double, Index>> order;
  const Eigen::VectorXd values = Rows(result.d);
  std::fill(set_.violated.begin(), set_.violated.end(), 0);
  for (Index c = 0; c < set_.n + set_.m; ++c) {
    set_.side[c] = 0;
    if (set_.is_hard_equality(c)) {
      set_.side[c] = 1;
      order.emplace_back(-kInfinity, c);
      continue;
    }
    const bool is_row = c >= set_.n;
    const double value = is_row ? values[c - set_.n] : result.d[c];
    const double y = is_row ? result.y[c - set_.n] : result.z[c];
    if (is_row && qp_->is_soft(c - set_.n)) {
      const double slack = 1e-7 * std::max(1.0, std::abs(value));
      if (value > set_.upper(c) + slack) set_.violated[c - set_.n] = 1;
      if (value < set_.lower(c) - slack) set_.violated[c - set_.n] = -1;
      if (set_.violated[c - set_.n] != 0) continue;
    }
    // Interior-point solvers leave small multipliers everywhere.
    if (y > 0.0 && y > set_.upper(c) - value) set_.side[c] = 1;
    if (y < 0.0 && -y > value - set_.lower(c)) set_.side[c] = -1;
    if (set_.side[c] != 0) order.emplace_back(-std::abs(y) * set_.norms[c], c);
  }
  std::sort(order.begin(), order.end());
  if (prune) Prune(order);
}

void ActiveSet::GuessEqualities() {
  std::vector<std::pair<double, Index>> order;
  std::fill(set_.violated.begin(), set_.violated.end(), 0);
  for (Index c = 0; c < set_.n + set_.m; ++c) {
    set_.side[c] = set_.is_hard_equality(c) ? 1 : 0;
    if (set_.side[c] != 0) order.emplace_back(0.0, c);
  }
  Prune(order);
}

// Keeps the first of the given constraints whose normals are independent.
void ActiveSet::Prune(const std::vector<std::pair<double, Index>>& order) {
  if (!has_rows_) {
    rows_ = qp_->a->ToDense().transpose();
    has_rows_ = true;
  }
  Eigen::MatrixXd basis(set_.n, std::min<Index>(order.size(), set_.n));
  Index size = 0;
  for (const auto& [unused, c] : order) {
    bool keep = false;
    if (size < set_.n) {
      Eigen::VectorXd v = Eigen::VectorXd::Zero(set_.n);
      if (c < set_.n) {
        v[c] = 1.0;
      } else {
        v = rows_.col(c - set_.n) / set_.norms[c];
      }
      for (int pass = 0; pass < 2; ++pass) {
        v -= basis.leftCols(size) *
             (basis.leftCols(size).transpose() * v).eval();
      }
      const double rest = v.norm();
      keep = rest > kDependent;
      if (keep) basis.col(size++) = v / rest;
    }
    if (!keep) set_.side[c] = 0;
  }
}

bool ActiveSet::TryDirectly(QpResult* result) {
  d_.setZero(set_.n);
  for (Index c = 0; c < set_.n + set_.m; ++c) {
    if (set_.side[c] != 0 && std::isinf(set_.bound(c))) return false;
  }
  if (step_->Compute(set_, d_, &p_, &y_, &z_) != Direction::kNewton)
    return false;
  d_ += p_;
  const Eigen::VectorXd values = Rows(d_);
  for (Index c = 0; c < set_.n + set_.m; ++c) {
    const double value = c < set_.n ? d_[c] : values[c - set_.n];
    const double slack =
        (set_.is_hard_equality(c) ? kConsistentEqualities : tolerance_) *
        std::max(1.0, std::abs(value));
    const int out = c < set_.n ? 0 : set_.violated[c - set_.n];
    if (out > 0 ? value < set_.upper(c) : value > set_.upper(c) + slack)
      return false;
    if (out < 0 ? value > set_.lower(c) : value < set_.lower(c) - slack)
      return false;
  }
  if (FindRelease() >= 0) return false;
  Write(result);
  return true;
}

QpStatus ActiveSet::Run(int limit, QpResult* result, int* steps) {
  d_ = result->d;
  Clip();
  for (*steps = 0; *steps < limit; ++*steps) {
    if (qp_->is_late()) return QpStatus::kTimeLimit;
    const Direction direction = step_->Compute(set_, d_, &p_, &y_, &z_);
    if (direction == Direction::kFailed) return QpStatus::kFailed;
    double length = direction == Direction::kNewton ? 1.0 : kInfinity;
    if (direction == Direction::kDown) {
      const double full = Slope(p_);
      const double curvature = Curvature(p_);
      if (!(full < 0.0)) return QpStatus::kFailed;
      if (curvature > 0.0) length = -full / curvature;
    }
    int side = 0;
    const Index blocking = FindBlocking(&length, &side);
    if (std::isinf(length)) return QpStatus::kUnbounded;
    if (direction == Direction::kDown && blocking >= 0 && blocking < set_.n &&
        Project(length)) {
      continue;
    }
    d_ += length * p_;
    if (blocking >= 0) {
      set_.side[blocking] = static_cast<signed char>(side);
      if (blocking >= set_.n) set_.violated[blocking - set_.n] = 0;
      if (blocking < set_.n) d_[blocking] = set_.bound(blocking);
      continue;
    }
    // The multipliers belong to the shifted Hessian.
    if (direction == Direction::kDown) continue;
    const Index release = FindRelease();
    if (release < 0) {
      Write(result);
      return QpStatus::kSolved;
    }
    Release(release);
  }
  return QpStatus::kIterationLimit;
}

double ActiveSet::Slope(const Eigen::VectorXd& p) const {
  Eigen::VectorXd slope = qp_->gradient + qp_->diagonal.cwiseProduct(d_);
  if (qp_->hessian != nullptr) qp_->hessian->MultiplyAdd(1.0, d_, slope);
  double sum = slope.dot(p);
  if (qp_->row_weight.size() == 0) return sum;
  const Eigen::VectorXd speeds = Rows(p);
  for (Index i = 0; i < set_.m; ++i) {
    if (set_.violated[i] != 0) {
      sum += set_.violated[i] * qp_->row_weight[i] * speeds[i];
    }
  }
  return sum;
}

double ActiveSet::Curvature(const Eigen::VectorXd& p) const {
  Eigen::VectorXd product = qp_->diagonal.cwiseProduct(p);
  if (qp_->hessian != nullptr) qp_->hessian->MultiplyAdd(1.0, p, product);
  return product.dot(p);
}

bool ActiveSet::Project(double length) {
  const auto place = [&](double t) -> Eigen::VectorXd {
    return (d_ + t * p_).cwiseMax(qp_->lower).cwiseMin(qp_->upper);
  };
  const auto is_feasible = [&](const Eigen::VectorXd& d) {
    const Eigen::VectorXd values = Rows(d);
    for (Index i = 0; i < set_.m; ++i) {
      const Index c = set_.n + i;
      const double slack = tolerance_ * set_.norms[c];
      // Rows keep their side, so the working set stays right.
      const int out = set_.violated[i];
      if (set_.side[c] != 0) {
        if (std::abs(values[i] - set_.bound(c)) > slack) return false;
      } else if (out > 0 ? values[i] < set_.upper(c)
                         : values[i] > set_.upper(c) + slack) {
        return false;
      } else if (out < 0 ? values[i] > set_.lower(c)
                         : values[i] < set_.lower(c) - slack) {
        return false;
      }
    }
    return true;
  };
  Eigen::VectorXd best = place(length);
  double least = QpObjective(*qp_, best);
  bool improved = false;
  // Until every variable is at a bound, or the objective rises.
  double t = std::max(length, 1e-3);
  for (int k = 0; k < 30; ++k, t *= 2.0) {
    const Eigen::VectorXd next = place(t);
    const double value = QpObjective(*qp_, next);
    if (!(value < least) || !is_feasible(next)) {
      if (improved || k > 0) break;
      continue;
    }
    best = next;
    least = value;
    improved = true;
  }
  if (!improved) return false;
  for (Index j = 0; j < set_.n; ++j) {
    if (set_.side[j] != 0 || p_[j] == 0.0) continue;
    if (best[j] == qp_->upper[j] && p_[j] > 0.0) set_.side[j] = 1;
    if (best[j] == qp_->lower[j] && p_[j] < 0.0) set_.side[j] = -1;
  }
  d_ = best;
  return true;
}

void ActiveSet::Normals(Eigen::MatrixXd* normals,
                        Eigen::VectorXd* values) const {
  const Index count =
      (set_.n + set_.m) - std::count(set_.side.begin(), set_.side.end(), 0);
  normals->setZero(set_.n, count);
  values->setZero(count);
  Index k = 0;
  for (Index c = 0; c < set_.n + set_.m; ++c) {
    if (set_.side[c] == 0) continue;
    if (c < set_.n) {
      (*normals)(c, k) = 1.0;
    } else {
      normals->col(k) = rows_.col(c - set_.n) / set_.norms[c];
    }
    const double bound = set_.bound(c);
    (*values)[k++] = std::isinf(bound) ? 0.0 : bound / set_.norms[c];
  }
}

// The first constraint that d_ + length * p_ meets, shortening `length`. A
// finite step may cross constraints by the tolerance. At a vertex the step is
// only rounding error, and would meet constraints that depend on the active
// ones.
Index ActiveSet::FindBlocking(double* length, int* side) const {
  const Eigen::VectorXd values = Rows(d_);
  const Eigen::VectorXd speeds = Rows(p_);
  const double size = MaxAbs(p_);
  Index blocking = -1;
  double best_speed = 0.0;
  const double full = *length;
  const auto meet = [&](Index c, double distance, double speed, int s) {
    if (std::isinf(distance)) return;
    if (full * std::abs(speed) - distance <= tolerance_ * set_.norms[c]) return;
    const double t = std::max(0.0, distance) / std::abs(speed);
    const double relative = std::abs(speed) / set_.norms[c];
    if (t < *length || (t == *length && relative > best_speed)) {
      *length = t;
      *side = s;
      blocking = c;
      best_speed = relative;
    }
  };
  for (Index c = 0; c < set_.n + set_.m; ++c) {
    if (set_.side[c] != 0 || set_.is_hard_equality(c)) continue;
    const bool is_row = c >= set_.n;
    const double speed = is_row ? speeds[c - set_.n] : p_[c];
    if (std::abs(speed) <= 1e-12 * size * set_.norms[c]) continue;
    const double value = is_row ? values[c - set_.n] : d_[c];
    const int out = is_row ? set_.violated[c - set_.n] : 0;
    if (out > 0) {
      if (speed < 0.0) meet(c, value - set_.upper(c), speed, 1);
    } else if (out < 0) {
      if (speed > 0.0) meet(c, set_.lower(c) - value, speed, -1);
    } else if (speed > 0.0) {
      meet(c, set_.upper(c) - value, speed, 1);
    } else {
      meet(c, value - set_.lower(c), speed, -1);
    }
  }
  return blocking;
}

// The active constraint whose multiplier is most wrong, or -1.
Index ActiveSet::FindRelease() const {
  Index worst = -1;
  double most = multiplier_tolerance_;
  for (Index c = 0; c < set_.n + set_.m; ++c) {
    if (set_.side[c] == 0 || set_.is_hard_equality(c)) continue;
    const double y = c < set_.n ? z_[c] : y_[c - set_.n];
    double wrong = set_.lower(c) == set_.upper(c) ? 0.0 : -set_.side[c] * y;
    if (c >= set_.n && qp_->is_soft(c - set_.n)) {
      wrong = std::max(wrong, std::abs(y) - qp_->row_weight[c - set_.n]);
    }
    wrong *= set_.norms[c];
    if (wrong > most) {
      most = wrong;
      worst = c;
    }
  }
  return worst;
}

void ActiveSet::Release(Index c) {
  if (c >= set_.n && qp_->is_soft(c - set_.n)) {
    // If the sign is right, the multiplier was above its weight.
    const double y = y_[c - set_.n];
    if (set_.lower(c) == set_.upper(c) || set_.side[c] * y > 0.0) {
      set_.violated[c - set_.n] = y > 0.0 ? 1 : -1;
    }
  }
  set_.side[c] = 0;
}

void ActiveSet::Write(QpResult* result) {
  Clip();
  result->status = QpStatus::kSolved;
  result->d = d_;
  result->y = y_;
  result->z = z_;
  // Within the tolerance, signs may still be wrong.
  for (Index c = 0; c < set_.n + set_.m; ++c) {
    if (set_.side[c] == 0 || set_.lower(c) == set_.upper(c)) continue;
    double& y = c < set_.n ? result->z[c] : result->y[c - set_.n];
    if (set_.side[c] * y < 0.0) y = 0.0;
  }
}

}  // namespace talweg
