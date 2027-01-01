#pragma once

#include <vector>

namespace bench {

// Everything needed to judge a point, evaluated at that point by the caller
// from the original problem, in the user's units:
//
//   minimize f(x)  subject to  c_lower <= c(x) <= c_upper,
//                              x_lower <=  x   <= x_upper,
//
//   L = f + lambda' c + z' x.
//
// lambda and z come from the solver under test. Nothing else does.
struct KktPoint {
  double objective = 0.0;
  std::vector<double> gradient;
  std::vector<double> x, x_lower, x_upper;
  std::vector<double> c, c_lower, c_upper;
  // The Jacobian of c as triplets. Repeated entries add up.
  std::vector<int> jacobian_rows, jacobian_cols;
  std::vector<double> jacobian_values;
  std::vector<double> lambda, z;
};

// Residuals as defined under "When a solve ends" in docs/methods.md. If any
// input is not finite, or a bound is NaN, all but `scale` are infinite.
struct KktResiduals {
  // Largest violation of any constraint or bound.
  double violation = 0.0;
  // Largest entry of |grad f + J' lambda + z|, before dividing by `scale`. A
  // multiplier that points at a missing bound also counts here, because it has
  // the wrong sign and should have been zero.
  double stationarity = 0.0;
  // The same for each variable alone: the largest min(r^2, r / T_j), where r is
  // |grad f + J' lambda + z|_j and
  //
  //   T_j = max(1, |grad f|_inf, |z_j| + sum_i |lambda_i| max(1, |J_ij|))
  //
  // over the entries of J. An error of r costs about r^2 in the objective where
  // the curvature is 1. More than that is excused only relative to the units
  // of the objective, or to what an error in an entry of J does. So a large
  // multiplier excuses errors only in variables that its row depends on. A
  // multiplier that points at a missing bound counts as r too, with the least
  // T_j that it meets.
  double imbalance = 0.0;
  // Largest |multiplier| * |distance to the bound its sign selects|, before
  // dividing by `scale`. Equalities have none.
  double complementarity = 0.0;
  // s = max(100, mean |multiplier|) / 100. The mean is over all constraints
  // and all variables that have a bound.
  double scale = 1.0;
};

KktResiduals ComputeKktResiduals(const KktPoint& point);

// True if violation <= tolerance, stationarity / scale <= tolerance,
// imbalance <= tolerance, complementarity / scale <= tolerance, and the
// unscaled caps hold: 1 for stationarity and 1e-4 for complementarity.
bool IsKktPoint(const KktResiduals& residuals, double tolerance);

// Measures how close an infeasible point is to a local minimum of the
// constraint violation, over x within its bounds. Zero means exactly
// stationary; a value of order 1 means a small step clearly reduces the
// violation. Returns the smaller of two measures, because solvers minimize
// different norms of the violation v(x):
//
//   sum of squares: |projected J' v|_inf / |v|_inf
//   sum of |v|:     min over epsilon-subgradients y of |projected J' y|_inf,
//                   with epsilon = 1e-4 |v|_inf
//
// both divided by min(1, |v|_inf). Without that, a row multiplied by 1e-4 would
// look stationary everywhere. No first-order test is free of scaling: a tiny
// Jacobian at a large violation still passes, so this never proves a problem
// infeasible.
//
// Infinite if x is outside its bounds by more than `tolerance`, if no
// constraint is violated by more than `tolerance`, or if any input is not
// finite. lambda / max |lambda| is tried as a first guess for y, since an
// infeasible solve often returns it. Only valid subgradients are ever used, so
// a wrong lambda does no harm.
double InfeasibilityStationarity(const KktPoint& point, double tolerance);

}  // namespace bench
