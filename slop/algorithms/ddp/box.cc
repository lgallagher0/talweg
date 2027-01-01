#include "slop/algorithms/ddp/box.h"

#include <algorithm>
#include <cmath>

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
    for (auto* v : {&a.lower, &a.upper, &a.feed, &a.grad, &a.delta, &a.trial})
      v->resize(s.nu);
    a.free.resize(s.nu);
    gains_.state.emplace_back(s.nu, s.nx);
  }
}

// Projected Newton on the control block (Tassa, Mansard & Todorov, 2014).
// Reuse the final free Cholesky factor for every column of feedback.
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
  // Two controls need no iterations: test the unconstrained point, then the
  // four edges of the box.
  if (m == 2) {
    const double a = H(0, 0), b = H(1, 0), c = H(1, 1);
    if (!(a > 0)) return false;
    const double t = b / a, pivot = c - b * t;
    if (!(pivot > 0)) return false;
    feed[1] = (t * g[n] - g[n + 1]) / pivot;
    feed[0] = -g[n] / a - t * feed[1];
    if ((feed.array() > lower.array()).all() &&
        (feed.array() < upper.array()).all()) {
      gain.row(1) = (t * G.row(0) - G.row(1)) / pivot;
      gain.row(0) = -G.row(0) / a - t * gain.row(1);
      return true;
    }
    // The edge minimizer is optimal if its normal force points outward.
    // At a corner both feedback rows vanish.
    for (Index i = 0; i < 2; ++i) {
      const Index j = 1 - i;
      for (double bound : {lower[i], upper[i]}) {
        if (!std::isfinite(bound)) continue;
        double other =
            std::clamp(-(g[n + j] + b * bound) / H(j, j), lower[j], upper[j]);
        double normal = g[n + i] + H(i, i) * bound + b * other;
        if ((bound == lower[i] && normal >= 0) ||
            (bound == upper[i] && normal <= 0)) {
          feed[i] = bound;
          feed[j] = other;
          if (lower[j] < other && other < upper[j])
            gain.row(j) = -G.row(j) / H(j, j);
          return true;
        }
      }
    }
    // Roundoff can reject every edge where the active set is about to change.
    // The loop below has a tolerance for that.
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
  feed = feed.cwiseMax(lower).cwiseMin(upper);
  Index previous = m;
  for (int iter = 0; iter < 64; ++iter) {
    grad.noalias() = H * feed;
    grad += g.tail(m);
    Index count = 0;
    bool same = true;
    double error = 0;
    for (Index i = 0; i < m; ++i) {
      if ((feed[i] <= lower[i] && grad[i] >= 0) ||
          (feed[i] >= upper[i] && grad[i] <= 0))
        continue;
      same &= free[count] == i;
      free[count++] = i;
      error = std::max(error, std::abs(grad[i]));
    }
    if ((!same || previous != count) && !factorize(count)) return false;
    previous = count;
    if (error <= 1e-11 * (1 + g.tail(m).lpNorm<Eigen::Infinity>())) {
      for (Index j = 0; j < n; ++j) {
        auto col = gain.col(j);
        for (Index i = 0; i < count; ++i) col[free[i]] = -G(free[i], j);
        solve(count, col);
      }
      return true;
    }
    delta.setZero();
    for (Index i = 0; i < count; ++i) delta[free[i]] = -grad[free[i]];
    solve(count, delta);
    // Test actual model reduction along the projected path. When the
    // Newton direction points out of the box, try steepest descent.
    bool moved = false;
    for (int pass = 0; pass < 2 && !moved; ++pass) {
      if (pass) delta = -grad / H.diagonal().maxCoeff();
      for (double alpha = 1; alpha > 1e-12; alpha *= 0.5) {
        trial = (feed + alpha * delta).cwiseMax(lower).cwiseMin(upper) - feed;
        double slope = grad.dot(trial);
        double curve = 0;
        for (Index i = 0; i < m; ++i) curve += trial[i] * H.col(i).dot(trial);
        if (slope < 0 && 0.5 * curve <= -0.9 * slope) {
          feed = (feed + alpha * delta).cwiseMax(lower).cwiseMin(upper);
          moved = true;
          break;
        }
      }
    }
    if (!moved) return false;
  }
  return false;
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
