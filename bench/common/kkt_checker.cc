#include "bench/common/kkt_checker.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <utility>

namespace bench {
namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kStationarityCap = 1.0;
constexpr double kComplementarityCap = 1e-4;
// Of the search for a proof of infeasibility: about two seconds.
constexpr double kMaxSearchOperations = 1e9;

bool AllFinite(const std::vector<double>& values) {
  return std::all_of(values.begin(), values.end(),
                     [](double v) { return std::isfinite(v); });
}

constexpr KktResiduals kUnusable = {.violation = kInfinity,
                                    .stationarity = kInfinity,
                                    .imbalance = kInfinity,
                                    .complementarity = kInfinity};

// Bounds may be infinite but not NaN, which no comparison would ever violate.
bool HasNan(const std::vector<double>& values) {
  return std::any_of(values.begin(), values.end(),
                     [](double v) { return std::isnan(v); });
}

bool BoundsHaveNan(const KktPoint& p) {
  return HasNan(p.x_lower) || HasNan(p.x_upper) || HasNan(p.c_lower) ||
         HasNan(p.c_upper);
}

bool IsFinite(const KktPoint& p) {
  return !BoundsHaveNan(p) && std::isfinite(p.objective) &&
         AllFinite(p.gradient) && AllFinite(p.x) && AllFinite(p.c) &&
         AllFinite(p.jacobian_values) && AllFinite(p.lambda) && AllFinite(p.z);
}

// Positive above the upper bound, negative below the lower bound, else zero.
double SignedViolation(double value, double lower, double upper) {
  if (value > upper) return value - upper;
  if (value < lower) return value - lower;
  return 0.0;
}

// Adds J' y to `result`.
void AddJacobianTransposeTimes(const KktPoint& p, const std::vector<double>& y,
                               std::vector<double>* result) {
  for (size_t k = 0; k < p.jacobian_values.size(); ++k) {
    (*result)[p.jacobian_cols[k]] +=
        p.jacobian_values[k] * y[p.jacobian_rows[k]];
  }
}

// The least tolerance that allows the error `r` in the gradient. See
// `imbalance`.
double Imbalance(double r, double terms) { return std::min(r * r, r / terms); }

// Updates the residuals for one multiplier of a quantity with bounds. `terms`
// is T_j, the least one for a row.
void AddMultiplier(double multiplier, double value, double lower, double upper,
                   double terms, KktResiduals* residuals) {
  if (lower == upper || multiplier == 0.0) return;
  const double bound = multiplier > 0.0 ? upper : lower;
  if (std::isinf(bound)) {
    residuals->stationarity =
        std::max(residuals->stationarity, std::abs(multiplier));
    residuals->imbalance =
        std::max(residuals->imbalance, Imbalance(std::abs(multiplier), terms));
  } else {
    residuals->complementarity =
        std::max(residuals->complementarity,
                 std::abs(multiplier) * std::abs(value - bound));
  }
}

// Drops the entries of a gradient that a bound on x absorbs: there, moving
// along -g would leave the bounds.
double Projected(const KktPoint& p, size_t j, double g, double tolerance) {
  const bool at_lower = p.x[j] <= p.x_lower[j] + tolerance;
  const bool at_upper = p.x[j] >= p.x_upper[j] - tolerance;
  if ((g > 0.0 && at_lower) || (g < 0.0 && at_upper)) return 0.0;
  return g;
}

double ProjectedNorm(const KktPoint& p, const std::vector<double>& g,
                     double tolerance) {
  double norm = 0.0;
  for (size_t j = 0; j < g.size(); ++j) {
    norm = std::max(norm, std::abs(Projected(p, j, g[j], tolerance)));
  }
  return norm;
}

struct Interval {
  double lower;
  double upper;
};

// The epsilon-subgradients of max(0, excess): slopes of lines that never rise
// more than epsilon above it. Allowing a small epsilon means a row close to its
// bound counts as sitting on it, in proportion to how close it is.
Interval HingeSlopes(double excess, double epsilon) {
  if (std::isinf(excess)) return {0.0, 0.0};  // There is no bound.
  const double slack = excess == 0.0 ? 1.0 : epsilon / std::abs(excess);
  return excess > 0.0 ? Interval{std::max(0.0, 1.0 - slack), 1.0}
                      : Interval{0.0, std::min(1.0, slack)};
}

// Minimizes |projected J' y|_2 over epsilon-subgradients y of the sum of
// violations, one row at a time, starting from the valid y closest to `hint`.
// Every y tried is valid, so neither a bad hint nor stopping early can make a
// point look stationary when it is not.
double AbsoluteStationarity(const KktPoint& p, const std::vector<double>& hint,
                            double tolerance, double epsilon) {
  const size_t m = p.c.size();
  std::vector<double> y(m), y_lower(m), y_upper(m);
  for (size_t i = 0; i < m; ++i) {
    // |violation| = max(0, c - c_upper) + max(0, c_lower - c).
    const Interval above = HingeSlopes(p.c[i] - p.c_upper[i], epsilon);
    const Interval below = HingeSlopes(p.c_lower[i] - p.c[i], epsilon);
    y_lower[i] = above.lower - below.upper;
    y_upper[i] = above.upper - below.lower;
    y[i] = std::clamp(hint[i], y_lower[i], y_upper[i]);
  }
  std::vector<std::vector<std::pair<int, double>>> rows(m);
  std::vector<double> squared_norm(m, 0.0);
  for (size_t k = 0; k < p.jacobian_values.size(); ++k) {
    const double v = p.jacobian_values[k];
    rows[p.jacobian_rows[k]].push_back({p.jacobian_cols[k], v});
    squared_norm[p.jacobian_rows[k]] += v * v;
  }
  double best = kInfinity;
  const double operations =
      5.0 * static_cast<double>(p.jacobian_values.size() + p.x.size() + m);
  const int max_sweeps = static_cast<int>(
      std::clamp(kMaxSearchOperations / operations, 20.0, 5000.0));
  for (int sweep = 0; sweep < max_sweeps && best > 1e-9; ++sweep) {
    std::vector<double> g(p.x.size(), 0.0);
    AddJacobianTransposeTimes(p, y, &g);
    best = std::min(best, ProjectedNorm(p, g, tolerance));
    for (size_t i = 0; i < m; ++i) {
      if (y_lower[i] == y_upper[i] || squared_norm[i] == 0.0) continue;
      double slope = 0.0;
      for (const auto& [j, v] : rows[i]) {
        slope += v * Projected(p, j, g[j], tolerance);
      }
      const double y_new =
          std::clamp(y[i] - slope / squared_norm[i], y_lower[i], y_upper[i]);
      for (const auto& [j, v] : rows[i]) g[j] += v * (y_new - y[i]);
      y[i] = y_new;
    }
  }
  return best;
}

}  // namespace

KktResiduals ComputeKktResiduals(const KktPoint& p) {
  if (!IsFinite(p)) return kUnusable;
  KktResiduals residuals;

  for (size_t i = 0; i < p.c.size(); ++i) {
    residuals.violation =
        std::max(residuals.violation,
                 std::abs(SignedViolation(p.c[i], p.c_lower[i], p.c_upper[i])));
  }
  for (size_t j = 0; j < p.x.size(); ++j) {
    residuals.violation =
        std::max(residuals.violation,
                 std::abs(SignedViolation(p.x[j], p.x_lower[j], p.x_upper[j])));
  }

  std::vector<double> lagrangian_gradient = p.gradient;
  AddJacobianTransposeTimes(p, p.lambda, &lagrangian_gradient);
  // T_j, and the least of them along each row.
  std::vector<double> terms(p.x.size()), row_terms(p.c.size(), kInfinity);
  double least_term = 1.0;
  for (size_t j = 0; j < p.x.size(); ++j) {
    terms[j] = std::abs(p.z[j]);
    least_term = std::max(least_term, std::abs(p.gradient[j]));
  }
  for (size_t k = 0; k < p.jacobian_values.size(); ++k) {
    terms[p.jacobian_cols[k]] += std::abs(p.lambda[p.jacobian_rows[k]]) *
                                 std::max(1.0, std::abs(p.jacobian_values[k]));
  }
  for (double& t : terms) t = std::max(least_term, t);
  for (size_t k = 0; k < p.jacobian_values.size(); ++k) {
    double& least = row_terms[p.jacobian_rows[k]];
    least = std::min(least, terms[p.jacobian_cols[k]]);
  }

  double multiplier_sum = 0.0;
  int multiplier_count = 0;
  for (size_t i = 0; i < p.c.size(); ++i) {
    AddMultiplier(p.lambda[i], p.c[i], p.c_lower[i], p.c_upper[i], row_terms[i],
                  &residuals);
    multiplier_sum += std::abs(p.lambda[i]);
    ++multiplier_count;
  }
  for (size_t j = 0; j < p.x.size(); ++j) {
    // Some multiplier always satisfies a fixed variable's equation, and
    // solvers that remove the variable never compute it.
    if (p.x_lower[j] == p.x_upper[j]) continue;
    const double error = std::abs(lagrangian_gradient[j] + p.z[j]);
    residuals.stationarity = std::max(residuals.stationarity, error);
    residuals.imbalance =
        std::max(residuals.imbalance, Imbalance(error, terms[j]));
    AddMultiplier(p.z[j], p.x[j], p.x_lower[j], p.x_upper[j], terms[j],
                  &residuals);
    if (std::isfinite(p.x_lower[j]) || std::isfinite(p.x_upper[j])) {
      multiplier_sum += std::abs(p.z[j]);
      ++multiplier_count;
    }
  }
  if (multiplier_count > 0) {
    residuals.scale =
        std::max(100.0, multiplier_sum / multiplier_count) / 100.0;
  }
  // Finite inputs can still overflow. NaN would slip through std::max.
  if (!AllFinite(lagrangian_gradient) || !std::isfinite(residuals.scale)) {
    return kUnusable;
  }
  return residuals;
}

bool IsKktPoint(const KktResiduals& r, double tolerance) {
  // Written so that a NaN anywhere gives false.
  return r.violation <= tolerance && r.stationarity / r.scale <= tolerance &&
         r.imbalance <= tolerance && r.complementarity / r.scale <= tolerance &&
         r.stationarity <= kStationarityCap &&
         r.complementarity <= kComplementarityCap;
}

double InfeasibilityStationarity(const KktPoint& p, double tolerance) {
  if (BoundsHaveNan(p)) return kInfinity;
  for (const std::vector<double>* values :
       {&p.x, &p.c, &p.jacobian_values, &p.lambda}) {
    if (!AllFinite(*values)) return kInfinity;
  }
  for (size_t j = 0; j < p.x.size(); ++j) {
    if (std::abs(SignedViolation(p.x[j], p.x_lower[j], p.x_upper[j])) >
        tolerance) {
      return kInfinity;
    }
  }
  std::vector<double> violation(p.c.size());
  double largest = 0.0;
  for (size_t i = 0; i < p.c.size(); ++i) {
    violation[i] = SignedViolation(p.c[i], p.c_lower[i], p.c_upper[i]);
    largest = std::max(largest, std::abs(violation[i]));
  }
  if (largest <= tolerance) return kInfinity;
  for (double& v : violation) v /= largest;
  std::vector<double> g(p.x.size(), 0.0);
  AddJacobianTransposeTimes(p, violation, &g);
  const double squares = ProjectedNorm(p, g, tolerance);
  const double epsilon = 1e-4 * largest;

  double largest_lambda = 0.0;
  for (double v : p.lambda)
    largest_lambda = std::max(largest_lambda, std::abs(v));
  std::vector<double> hint = p.lambda;
  for (double& v : hint) v = largest_lambda > 0.0 ? v / largest_lambda : 0.0;
  const std::vector<double> no_hint(p.c.size(), 0.0);
  const double stationarity =
      std::min({squares, AbsoluteStationarity(p, hint, tolerance, epsilon),
                AbsoluteStationarity(p, no_hint, tolerance, epsilon)});
  // This is the change in violation per unit step. A small violation needs only
  // a small change to vanish, so compare the change with its size.
  return stationarity / std::min(1.0, largest);
}

}  // namespace bench
