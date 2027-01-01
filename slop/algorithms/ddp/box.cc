#include "slop/algorithms/ddp/box.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace slop {
BoxSweep::BoxSweep(const ProblemInfo& info) : info_(info) {
  for (const auto& s : info.ocp->stages) {
    auto& a = stages_.emplace_back();
    Index n = s.nx + s.nu;
    a.h.resize(n, n);
    a.value.resize(s.nx, s.nx);
    a.dynamics.resize(s.num_dynamics, n);
    a.product.resize(s.num_dynamics, n);
    a.factor.resize(s.nu, s.nu);
    a.g.resize(n);
    a.slope.resize(s.nx);
    a.offset.resize(s.num_dynamics);
    a.work.resize(s.num_dynamics);
    for (auto* v : {&a.lower, &a.upper, &a.feed, &a.grad, &a.delta})
      v->resize(s.nu);
    a.free.resize(s.nu);
    gains_.state.emplace_back(s.nu, s.nx);
  }
}

// Minimizes over the controls inside of their bounds: an active-set method that
// starts from the unconstrained minimum, clipped. Newton's method with
// projections, as in Tassa, Mansard and Todorov (2014), stalls where a penalty
// couples the controls. The final Cholesky factor of the free controls also
// gives their feedback.
bool BoxSweep::Stage::Policy(Eigen::MatrixXd& gain) {
  const Index m = gain.rows(), n = gain.cols();
  if (!m) return true;
  auto H = h.bottomRightCorner(m, m);
  auto G = h.bottomLeftCorner(m, n);
  gain.setZero();
  if (m == 1) {
    if (!(H(0, 0) > 0)) return false;
    double k = -g[n] / H(0, 0);
    feed[0] = std::clamp(k, lower[0], upper[0]);
    if (lower[0] < k && k < upper[0]) gain = -G / H(0, 0);
    return true;
  }
  // Factor on the free indices. Store inverse pivots on the diagonal.
  auto factorize = [&](Index count) {
    for (Index i = 0; i < count; ++i) {
      for (Index j = 0; j <= i; ++j) {
        double x = H(free[i], free[j]);
        for (Index k = 0; k < j; ++k) x -= factor(i, k) * factor(j, k);
        if (j == i) {
          if (!(x > 0)) return false;
          factor(i, i) = 1 / std::sqrt(x);
        } else
          factor(i, j) = x * factor(j, j);
      }
    }
    return true;
  };
  auto solve = [&](Index count, auto& b) {
    for (Index i = 0; i < count; ++i) {
      for (Index j = 0; j < i; ++j) b[free[i]] -= factor(i, j) * b[free[j]];
      b[free[i]] *= factor(i, i);
    }
    for (Index i = count; i-- > 0;) {
      for (Index j = i + 1; j < count; ++j)
        b[free[i]] -= factor(j, i) * b[free[j]];
      b[free[i]] *= factor(i, i);
    }
  };
  for (Index i = 0; i < m; ++i) free[i] = i;
  if (!factorize(m)) return false;
  feed = -g.tail(m);
  solve(m, feed);
  const bool inside = (feed.array() >= lower.array()).all() &&
                      (feed.array() <= upper.array()).all();
  feed = feed.cwiseMax(lower).cwiseMin(upper);

  // Frees every control but those that the gradient holds at a bound. Returns
  // whether that changes anything.
  Index count = inside ? m : 0;
  const auto update_free = [&] {
    const Index previous = count;
    bool same = true;
    count = 0;
    for (Index i = 0; i < m; ++i) {
      const bool at_lower = feed[i] <= lower[i], at_upper = feed[i] >= upper[i];
      if (at_lower || at_upper) {
        // A bound on what the roundoff of feed and of these sums does to
        // grad[i]. Where the multiplier is zero, roundoff alone could otherwise
        // free a control again and again.
        const double error =
            static_cast<double>(2 * (m + 1)) *
            std::numeric_limits<double>::epsilon() *
            (std::abs(g[n + i]) + H.col(i).cwiseAbs().dot(feed.cwiseAbs()));
        if ((at_lower && grad[i] >= -error) || (at_upper && grad[i] <= error)) {
          continue;
        }
      }
      same &= free[count] == i;
      free[count++] = i;
    }
    return !same || count != previous;
  };
  // Every step ends at the minimum over the free controls, or stops at the
  // first bound on the way there and holds that control. Each of these minima
  // is lower than the last one, so few are needed.
  bool stopped = false;
  for (Index step = 0;; ++step) {
    grad = g.tail(m);
    grad.noalias() += H * feed;
    if (!stopped && !update_free()) break;
    if (step == 10 * m || !factorize(count)) return false;
    delta = -grad;
    solve(count, delta);
    double length = 1.0;
    Index first = count;
    for (Index i = 0; i < count; ++i) {
      const Index j = free[i];
      const double room = (delta[j] > 0 ? upper[j] : lower[j]) - feed[j];
      if (std::abs(room) < length * std::abs(delta[j])) {
        length = room / delta[j];
        first = i;
      }
    }
    for (Index i = 0; i < count; ++i) feed[free[i]] += length * delta[free[i]];
    stopped = first < count;
    if (stopped) {
      const Index j = free[first];
      feed[j] = delta[j] > 0 ? upper[j] : lower[j];
      --count;
      for (Index i = first; i < count; ++i) free[i] = free[i + 1];
    }
  }
  for (Index j = 0; j < n; ++j) {
    auto col = gain.col(j);
    for (Index i = 0; i < count; ++i) col[free[i]] = -G(free[i], j);
    solve(count, col);
  }
  return true;
}

bool BoxSweep::Solve(const KktSystem& system, const Eigen::VectorXd& rhs,
                     const Eigen::VectorXd& point, Eigen::VectorXd& solution) {
  const auto& stages = info_.ocp->stages;
  const Index N = static_cast<Index>(stages.size());
  const auto b = rhs.tail(info_.num_rows);
  for (Index k = N; k-- > 0;) {
    const auto& s = stages[k];
    const Index nx = s.nx, nu = s.nu, n = nx + nu, d = s.num_dynamics;
    auto& a = stages_[k];
    auto& K = gains_.state[k];
    const auto J = system.jacobian->stage(k);
    if (system.hessian)
      a.h = system.hessian->stage(k).selfadjointView<Eigen::Lower>();
    else
      a.h.setZero();
    a.h.diagonal() += system.diagonal.segment(s.x, n);
    a.g = -rhs.segment(s.x, n);
    for (Index i = 0; i < s.num_constraints; ++i) {
      Index r = s.constraints + i;
      auto row = J.row(d + i);
      if (system.kinds[r] == RowKind::kInactive)
        a.g += b[r] * row.transpose();
      else {
        double rho = 1 / system.d[r];
        a.g -= rho * b[r] * row.transpose();
        a.h.noalias() += rho * row.transpose() * row;
      }
    }
    if (d) {
      auto& next = stages_[k + 1];
      auto scale = info_.row_scale.segment(s.dynamics, d);
      a.dynamics = J.topRows(d).array().colwise() / scale.array();
      a.offset = -b.segment(s.dynamics, d).cwiseQuotient(scale);
      a.product.noalias() = next.value * a.dynamics;
      a.h.noalias() += a.dynamics.transpose() * a.product;
      a.work.noalias() = next.value * a.offset;
      a.work += next.slope;
      a.g.noalias() += a.dynamics.transpose() * a.work;
    }
    auto u = point.segment(info_.stage_points[k].u, nu);
    a.lower = info_.lower.segment(s.u, nu) - u;
    a.upper = info_.upper.segment(s.u, nu) - u;
    if (!a.Policy(K)) return false;
    // On free rows Qu + Quu k = 0 and Qux + Quu K = 0.
    // On active rows K = 0, but k may still be nonzero.
    a.value = a.h.topLeftCorner(nx, nx);
    a.slope = a.g.head(nx);
    if (nu) {
      auto cross = a.h.topRightCorner(nx, nu);
      a.value.noalias() += cross * K;
      // It is symmetric but for roundoff, which would grow from stage to stage.
      for (Index j = 1; j < nx; ++j) {
        a.value.col(j).head(j) = a.value.row(j).head(j).transpose();
      }
      a.slope.noalias() += cross * a.feed;
    }
  }

  auto y = solution.tail(info_.num_rows);
  Index first = info_.ocp->num_initial_rows;
  solution.head(first) =
      b.head(first).cwiseQuotient(info_.row_scale.head(first));
  for (Index k = 0; k < N; ++k) {
    const auto& s = stages[k];
    auto& a = stages_[k];
    auto dx = solution.segment(s.x, s.nx);
    auto du = solution.segment(s.u, s.nu);
    auto v = solution.segment(s.x, s.nx + s.nu);
    // Bound the linear prediction too so that the rollout has this
    // derivative at zero even if feedback reaches another limit.
    du.noalias() = gains_.state[k] * dx;
    du = (du + a.feed).cwiseMax(a.lower).cwiseMin(a.upper);
    Index r = k == 0 ? 0 : stages[k - 1].dynamics;
    auto costate = y.segment(r, s.nx);
    costate.noalias() = a.value * dx;
    costate += a.slope;
    costate.array() /= info_.row_scale.segment(r, s.nx).array();
    if (k == 0) costate = -costate;
    for (Index i = 0; i < s.num_constraints; ++i) {
      Index j = s.constraints + i;
      y[j] = system.kinds[j] == RowKind::kInactive
                 ? b[j]
                 : (system.jacobian->stage(k).row(s.num_dynamics + i).dot(v) -
                    b[j]) /
                       system.d[j];
    }
    if (s.num_dynamics) {
      auto next = solution.segment(stages[k + 1].x, s.num_dynamics);
      next.noalias() = a.dynamics * v;
      next += a.offset;
    }
  }
  return solution.allFinite();
}

}  // namespace slop
