#include "talweg/riccati/plain_stage.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "talweg/riccati/elimination.h"
#include "talweg/riccati/tiles.h"

namespace talweg::riccati {
namespace {

using tiles::Apply;
using tiles::ApplyTransposed;
using tiles::FactorPanel;
using tiles::Product;
using tiles::ProductLower;

constexpr int kDynamic = -1;

// The sizes, as constants for the compiler if they are known.
template <int kNx, int kNu>
struct Sizes {
  explicit Sizes(const PlainStage&) {}
  static constexpr Index nx = kNx;
  static constexpr Index nu = kNu;
  static constexpr Index n = kNx + kNu;
};
template <>
struct Sizes<kDynamic, kDynamic> {
  explicit Sizes(const PlainStage& stage)
      : nx(stage.nx), nu(stage.nu), n(stage.nx + stage.nu) {}
  const Index nx;
  const Index nu;
  const Index n;
};

template <int kNx, int kNu>
PivotStatus Factor(const PlainStage& stage, double* work) {
  const Sizes<kNx, kNu> size(stage);
  const Index nx = size.nx;
  const Index nu = size.nu;
  const Index n = size.n;
  // Everything here is ordered [u, x].
  double* m = work;
  double* f = m + n * n;  // [B A]'.
  double* w = f + n * nx;
  double* scaled_rows = f;  // Used after f.

  if (stage.hessian != nullptr) {
    const double* h = stage.hessian;
    const Index stride = stage.hessian_stride;
    for (Index j = 0; j < nu; ++j) {
      for (Index i = j; i < nu; ++i) {
        m[i + j * n] = h[nx + i + (nx + j) * stride];
      }
      for (Index i = 0; i < nx; ++i) {
        m[nu + i + j * n] = h[nx + j + i * stride];
      }
    }
    for (Index j = 0; j < nx; ++j) {
      for (Index i = j; i < nx; ++i) {
        m[nu + i + (nu + j) * n] = h[i + j * stride];
      }
    }
  } else {
    std::fill(m, m + n * n, 0.0);
  }
  for (Index j = 0; j < nu; ++j) m[j + j * n] += stage.diagonal[nx + j];
  for (Index j = 0; j < nx; ++j) {
    m[nu + j + (nu + j) * n] += stage.diagonal[j];
  }

  const double* jacobian = stage.jacobian;
  const Index stride = stage.jacobian_stride;
  if (!stage.last) {
    for (Index j = 0; j < nx; ++j) {
      for (Index i = 0; i < nu; ++i)
        f[i + j * n] = jacobian[j + (nx + i) * stride];
      for (Index i = 0; i < nx; ++i)
        f[nu + i + j * n] = jacobian[j + i * stride];
    }
    std::fill(w, w + n * nx, 0.0);
    if constexpr (kNx == kDynamic) {
      MultiplyAdd(1.0, Mat(f, n, nx), Mat(stage.p_next, nx, nx), Mat(w, n, nx));
      MultiplyTransposedAddLower(1.0, Mat(w, n, nx), Mat(f, n, nx),
                                 Mat(m, n, n), w + n * nx);
    } else {
      Product(1.0, n, nx, nx, f, n, {stage.p_next, 1, nx}, w, n);
      ProductLower(1.0, n, nx, w, n, {f, n, 1}, m, n);
    }
  }
  if (stage.num_rows > 0) {
    for (Index r = 0; r < stage.num_rows; ++r) {
      const double* row = jacobian + stage.rows[r];
      const double scale = 1.0 / std::sqrt(stage.d[stage.rows[r]]);
      double* column = scaled_rows + r * n;
      for (Index i = 0; i < nu; ++i) column[i] = scale * row[(nx + i) * stride];
      for (Index i = 0; i < nx; ++i) column[nu + i] = scale * row[i * stride];
    }
    ProductLower(1.0, n, stage.num_rows, scaled_rows, n, {scaled_rows, n, 1}, m,
                 n);
  }

  double* l = stage.l;
  double pivots[kNu == kDynamic ? 1 : kNu + 1];
  double* scale = kNu == kDynamic ? w : pivots;
  for (Index j = 0; j < nu; ++j) {
    scale[j] = m[j + j * n];
    for (Index i = j; i < n; ++i) l[i + j * n] = m[i + j * n];
  }
  double smallest;
  const PivotStatus status =
      FactorPanel(n, nu, l, n, scale, kPivotTolerance, &smallest);
  if (status != PivotStatus::kOk) return status;
  double* m_xx = m + nu + nu * n;
  if (nu > 0) ProductLower(-1.0, nx, nu, l + nu, n, {l + nu, n, 1}, m_xx, n);
  double* p = stage.p;
  double trace = 0.0;
  for (Index j = 0; j < nx; ++j) {
    trace += m_xx[j + j * n];
    for (Index i = j; i < nx; ++i) {
      p[i + j * nx] = p[j + i * nx] = m_xx[i + j * n];
    }
  }
  return std::isfinite(trace) ? PivotStatus::kOk : PivotStatus::kNotFinite;
}

template <int kNx, int kNu>
void Backward(const PlainStage& stage, const double* rhs, const double* rows,
              double* q) {
  const Sizes<kNx, kNu> size(stage);
  const Index nx = size.nx;
  const Index nu = size.nu;
  const Index n = size.n;
  double* w = stage.w;
  const double* jacobian = stage.jacobian;
  const Index stride = stage.jacobian_stride;
  for (Index i = 0; i < nx; ++i) q[i] = rhs[i];
  for (Index i = 0; i < nu; ++i) w[i] = rhs[nx + i];
  double* h = stage.by_row;
  if (!stage.last) {
    // Minus the gradient of the cost to go at t = -r.
    for (Index i = 0; i < nx; ++i) h[i] = stage.q_next[i];
    Apply(1.0, nx, nx, stage.p_next, nx, rows, h);
  }
  const auto add_rows = [&](Index num_rows) {
    ApplyTransposed(1.0, num_rows, nx, jacobian, stride, h, q);
    ApplyTransposed(1.0, num_rows, nu, jacobian + nx * stride, stride, h, w);
  };
  const Index num_dynamics = stage.last ? 0 : nx;
  if (stage.num_rows > 0) {
    const Index end = num_dynamics + stage.num_constraints;
    for (Index i = num_dynamics; i < end; ++i) h[i] = 0.0;
    for (Index r = 0; r < stage.num_rows; ++r) {
      const Index row = stage.rows[r];
      h[row] = rows[row] / stage.d[row];
    }
    add_rows(end);
  } else if (!stage.last) {
    add_rows(nx);  // A constant for the compiler.
  }
  const double* l = stage.l;
  for (Index j = 0; j < nu; ++j) {
    w[j] /= l[j + j * n];
    for (Index i = j + 1; i < nu; ++i) w[i] -= w[j] * l[i + j * n];
  }
  Apply(-1.0, nx, nu, l + nu, n, w, q);
}

template <int kNx, int kNu>
void Forward(const PlainStage& stage, double* v, double* rows) {
  const Sizes<kNx, kNu> size(stage);
  const Index nx = size.nx;
  const Index nu = size.nu;
  const Index n = size.n;
  const double* l = stage.l;
  const double* jacobian = stage.jacobian;
  const Index stride = stage.jacobian_stride;
  double* u = v + nx;
  for (Index i = 0; i < nu; ++i) u[i] = stage.w[i];
  ApplyTransposed(-1.0, nx, nu, l + nu, n, v, u);
  for (Index j = nu - 1; j >= 0; --j) {
    for (Index i = j + 1; i < nu; ++i) u[j] -= l[i + j * n] * u[i];
    u[j] /= l[j + j * n];
  }
  double* h = stage.by_row;
  const Index num_dynamics = stage.last ? 0 : nx;
  for (Index i = 0; i < num_dynamics; ++i) h[i] = -rows[i];
  if (stage.num_rows > 0) {
    const Index end = num_dynamics + stage.num_constraints;
    for (Index i = num_dynamics; i < end; ++i) h[i] = 0.0;
    Apply(1.0, end, n, jacobian, stride, v, h);
    for (Index r = 0; r < stage.num_rows; ++r) {
      const Index row = stage.rows[r];
      rows[row] = (h[row] - rows[row]) / stage.d[row];
    }
  } else if (!stage.last) {
    Apply(1.0, nx, n, jacobian, stride, v, h);
  }
  if (stage.last) return;
  double* t = v + n;
  for (Index i = 0; i < nx; ++i) t[i] = h[i];
  for (Index i = 0; i < nx; ++i) rows[i] = -stage.q_next[i];
  Apply(1.0, nx, nx, stage.p_next, nx, t, rows);
}

template <int kNx, int kNu>
constexpr PlainStageMethods kMethods = {&Factor<kNx, kNu>, &Backward<kNx, kNu>,
                                        &Forward<kNx, kNu>};

template <int... kNx, int... kNu>
PlainStageMethods Find(Index nx, Index nu, std::integer_sequence<int, kNx...>,
                       std::integer_sequence<int, kNu...>) {
  PlainStageMethods methods = kMethods<kDynamic, kDynamic>;
  ((nx == kNx && nu == kNu ? void(methods = kMethods<kNx, kNu>) : void()), ...);
  return methods;
}

}  // namespace

Index PlainStageWorkSize(Index nx, Index nu, Index num_rows) {
  const Index n = nx + nu;
  return n * (2 * n + 2 * nx + num_rows) + nu;
}

PlainStageMethods GetPlainStageMethods(Index nx, Index nu) {
  return Find(nx, nu,
              std::integer_sequence<int, 1, 2, 2, 3, 3, 4, 4, 4, 5, 6, 6, 6, 8,
                                    8, 9, 10, 12, 12, 13>(),
              std::integer_sequence<int, 1, 1, 2, 1, 2, 1, 2, 4, 2, 1, 2, 3, 2,
                                    4, 3, 4, 4, 6, 4>());
}

}  // namespace talweg::riccati
