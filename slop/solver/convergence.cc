#include "slop/solver/convergence.h"

#include <algorithm>
#include <cmath>
#include <variant>

namespace slop {
namespace {

// Positive above the upper bound, negative below the lower bound.
double SignedViolation(double value, double lower, double upper) {
  if (value > upper) return value - upper;
  if (value < lower) return value - lower;
  return 0.0;
}

// Keeps NaN, unlike std::max.
void Raise(double value, double* largest) {
  if (!(value <= *largest) && !std::isnan(*largest)) *largest = value;
}

// |multiplier| times the distance to the bound that its sign points to.
double Product(double multiplier, double value, double lower, double upper) {
  if (multiplier == 0.0) return 0.0;
  const double bound = multiplier > 0.0 ? upper : lower;
  if (std::isinf(bound)) return std::abs(multiplier);
  return std::abs(multiplier * (value - bound));
}

}  // namespace

KktResiduals ComputeResiduals(const ProblemInfo& info, const Point& point,
                              const ConstVectorRef& gradient) {
  const Iterate& it = point.iterate;
  const double f_scale = info.objective_scale;
  KktResiduals result{.primal = 0.0, .dual = 0.0, .complementarity = 0.0};
  double sum = 0.0;
  Index count = 0;

  for (Index i = 0; i < info.num_rows; ++i) {
    const double scale = info.row_scale[i];
    const double c = point.values.rows[i] / scale;
    const double lower = info.row_lower[i] / scale;
    const double upper = info.row_upper[i] / scale;
    const double lambda = it.lambda[i] * scale / f_scale;
    const double v = SignedViolation(c, lower, upper);
    sum += std::abs(lambda);
    ++count;
    const std::optional<Penalty>& soft = info.soft(i);
    if (!soft.has_value()) Raise(std::abs(v), &result.primal);
    if (info.row_type[i] == RowType::kFree) continue;
    if (soft.has_value()) {
      if (const auto* l2 = std::get_if<L2Penalty>(&*soft)) {
        Raise(std::abs(lambda - l2->weight * v), &result.dual);
        continue;
      }
      const double weight = std::get<L1Penalty>(*soft).weight;
      Raise(std::abs(lambda) - weight, &result.dual);
      if (v != 0.0) {
        // The multiplier's sign has to agree with the violation's.
        const double along = v > 0.0 ? lambda : -lambda;
        Raise((weight - along) * std::abs(v), &result.complementarity);
        continue;
      }
    }
    if (info.row_type[i] == RowType::kInequality) {
      Raise(Product(lambda, c, lower, upper), &result.complementarity);
    }
  }

  for (Index j = 0; j < info.num_steps; ++j) {
    const Index p = info.point_of_step[j];
    if (p >= 0) {
      Raise(std::abs(SignedViolation(it.x[p], info.lower[j], info.upper[j])),
            &result.primal);
    }
    if (info.fixed[j]) continue;
    Raise(std::abs(gradient[j]) / f_scale, &result.dual);
    if (!info.has_lower(j) && !info.has_upper(j)) continue;
    const double z = (it.z_upper[j] - it.z_lower[j]) / f_scale;
    Raise(Product(z, it.x[p], info.lower[j], info.upper[j]),
          &result.complementarity);
    sum += std::abs(z);
    ++count;
  }

  if (count > 0) {
    result.scale = std::max(100.0, sum / static_cast<double>(count)) / 100.0;
  }
  result.dual /= result.scale;
  result.complementarity /= result.scale;
  return result;
}

double RelativeError(const KktResiduals& r, const Tolerances& t) {
  double error = 0.0;
  Raise(r.primal / t.primal, &error);
  Raise(r.dual / t.dual, &error);
  Raise(r.complementarity / t.complementarity, &error);
  Raise(r.dual * r.scale / std::max(t.dual, t.dual_cap), &error);
  Raise(r.complementarity * r.scale /
            std::max(t.complementarity, t.complementarity_cap),
        &error);
  return error;
}

bool Passes(const KktResiduals& residuals, const Tolerances& tolerances,
            double factor) {
  return RelativeError(residuals, tolerances) <= factor;
}

bool HasInitialState(const ProblemInfo& info, const Point& point,
                     double tolerance) {
  if (info.ocp == nullptr) return true;
  for (Index i = 0; i < info.ocp->num_initial_rows; ++i) {
    const double v = SignedViolation(point.values.rows[i], info.row_lower[i],
                                     info.row_upper[i]);
    if (!(std::abs(v) <= tolerance * info.row_scale[i])) return false;
  }
  return true;
}

bool IsInitialCoordinate(const ProblemInfo& info, Index j) {
  return info.initial[j];
}

bool IsInfeasibleStationary(const ProblemInfo& info, const Point& point,
                            const Derivatives& derivatives,
                            const KktResiduals& residuals,
                            const Tolerances& tolerances) {
  constexpr double kStationary = 1e-5;
  // Close to feasible points, a vanishing Jacobian looks the same.
  if (!(residuals.primal > 10.0 * tolerances.primal)) return false;
  Eigen::VectorXd v = Eigen::VectorXd::Zero(info.num_rows);
  double largest = 0.0;
  for (Index i = 0; i < info.num_rows; ++i) {
    if (info.soft(i).has_value()) continue;
    v[i] = SignedViolation(point.values.rows[i], info.row_lower[i],
                           info.row_upper[i]) /
           info.row_scale[i];
    largest = std::max(largest, std::abs(v[i]));
  }
  // Penalty methods also leave the bounds of variables. Trading those against
  // rows proves nothing: anyone can satisfy a bound, and inside the bounds the
  // rows may well agree.
  for (Index j = 0; j < info.num_steps; ++j) {
    const Index p = info.point_of_step[j];
    if (p >= 0 &&
        !(std::abs(SignedViolation(point.iterate.x[p], info.lower[j],
                                   info.upper[j])) <= tolerances.primal)) {
      return false;
    }
  }
  if (!(largest > tolerances.primal)) return false;
  // The stored Jacobian is scaled by row.
  v.array() /= largest * info.row_scale.array();
  Eigen::VectorXd g = Eigen::VectorXd::Zero(info.num_steps);
  derivatives.jacobian.TransposeMultiplyAdd(1.0, v, g);
  const bool has_start = HasInitialState(info, point, tolerances.primal);
  for (Index j = 0; j < info.num_steps; ++j) {
    if (info.fixed[j] || (has_start && IsInitialCoordinate(info, j))) continue;
    if (const Index p = info.point_of_step[j]; p >= 0) {
      const double x = point.iterate.x[p];
      if (g[j] > 0.0 && x <= info.lower[j] + tolerances.primal) continue;
      if (g[j] < 0.0 && x >= info.upper[j] - tolerances.primal) continue;
    }
    // This is the change in violation per step of typical size. A small
    // violation needs only a small change to vanish.
    if (!(std::abs(g[j]) * info.step_size[j] <=
          kStationary * std::min(1.0, largest))) {
      return false;
    }
  }
  return true;
}

}  // namespace slop
