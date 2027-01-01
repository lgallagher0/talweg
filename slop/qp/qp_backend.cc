#include "slop/qp/qp_backend.h"

#include <cmath>

namespace slop {

double QpProblem::SecondsLeft() const {
  using Clock = std::chrono::steady_clock;
  if (deadline == Clock::time_point::max()) return kInfinity;
  return std::chrono::duration<double>(deadline - Clock::now()).count();
}

double Complementarity(double multiplier, double value, double lower,
                       double upper) {
  if (multiplier == 0.0) return 0.0;
  const double limit = multiplier > 0.0 ? upper : lower;
  if (std::isinf(limit)) return std::abs(multiplier);
  return std::abs(multiplier * (value - limit));
}

QpError CheckQp(const QpProblem& qp, const QpResult& result) {
  const Eigen::VectorXd& d = result.d;
  QpError error;
  if (!d.allFinite() || !result.y.allFinite() || !result.z.allFinite()) {
    return {kInfinity, kInfinity, kInfinity};
  }
  Eigen::VectorXd gradient =
      qp.diagonal.cwiseProduct(d) + qp.gradient + result.z;
  if (qp.hessian != nullptr) qp.hessian->MultiplyAdd(1.0, d, gradient);
  qp.a->TransposeMultiplyAdd(1.0, result.y, gradient);
  Eigen::VectorXd rows = Eigen::VectorXd::Zero(qp.a->rows());
  qp.a->MultiplyAdd(1.0, d, rows);

  for (Index j = 0; j < d.size(); ++j) {
    error.primal =
        std::max({error.primal, d[j] - qp.upper[j], qp.lower[j] - d[j]});
    error.dual = std::max(error.dual, std::abs(gradient[j]));
    error.complementarity =
        std::max(error.complementarity,
                 Complementarity(result.z[j], d[j], qp.lower[j], qp.upper[j]));
  }
  for (Index i = 0; i < rows.size(); ++i) {
    const double above = rows[i] - qp.row_upper[i];
    const double below = qp.row_lower[i] - rows[i];
    const double y = result.y[i];
    double product =
        Complementarity(y, rows[i], qp.row_lower[i], qp.row_upper[i]);
    if (!qp.is_soft(i)) {
      error.primal = std::max({error.primal, above, below});
    } else {
      const double weight = qp.row_weight[i];
      error.dual = std::max(error.dual, std::abs(y) - weight);
      // A violated row has the whole weight as its multiplier.
      if (above > 0.0) product = std::abs(weight - y) * above;
      if (below > 0.0) product = std::abs(weight + y) * below;
    }
    error.complementarity = std::max(error.complementarity, product);
  }
  return error;
}

void AcceptUsable(const QpProblem& qp, QpResult* result) {
  if (result->status == QpStatus::kIterationLimit &&
      CheckQp(qp, *result).largest() <= kUsableQpError) {
    result->status = QpStatus::kSolved;
  }
}

double QpObjective(const QpProblem& qp, const ConstVectorRef& d) {
  Eigen::VectorXd product = qp.diagonal.cwiseProduct(d);
  if (qp.hessian != nullptr) qp.hessian->MultiplyAdd(1.0, d, product);
  double value = 0.5 * product.dot(d) + qp.gradient.dot(d);
  if (qp.row_weight.size() == 0) return value;
  Eigen::VectorXd rows = Eigen::VectorXd::Zero(qp.a->rows());
  qp.a->MultiplyAdd(1.0, d, rows);
  for (Index i = 0; i < rows.size(); ++i) {
    if (!qp.is_soft(i)) continue;
    value += qp.row_weight[i] * std::max({0.0, rows[i] - qp.row_upper[i],
                                          qp.row_lower[i] - rows[i]});
  }
  return value;
}

}  // namespace slop
