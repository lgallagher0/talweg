#include "slop/problem/loss.h"

#include <cmath>

namespace slop {
namespace {

LossValue Evaluate(const LeastSquares&, double s) { return {s, 1.0, 0.0}; }

LossValue Evaluate(const Huber& loss, double s) {
  const double d = loss.delta;
  if (s <= d * d) return {s, 1.0, 0.0};
  const double r = std::sqrt(s);
  return {2.0 * d * r - d * d, d / r, -d / (2.0 * r * s)};
}

LossValue Evaluate(const Cauchy& loss, double s) {
  const double b = loss.delta * loss.delta;
  const double first = 1.0 / (1.0 + s / b);
  return {b * std::log1p(s / b), first, -first * first / b};
}

LossValue Evaluate(const Tukey& loss, double s) {
  const double b = loss.delta * loss.delta;
  if (s > b) return {b / 3.0, 0.0, 0.0};
  const double r = s / b;
  const double t = 1.0 - r;
  // The same as in loss.h. That form loses all digits where r is tiny.
  return {s * (1.0 - r * (1.0 - r / 3.0)), t * t, -2.0 * t / b};
}

LossValue Evaluate(const CustomLoss& loss, double s) {
  return loss.function->Evaluate(s);
}

}  // namespace

namespace loss_internal {

double Weight(const Loss& loss) {
  return std::visit([](const auto& l) { return l.weight; }, loss);
}

LossValue Evaluate(const Loss& loss, double squared_norm) {
  // No loss makes up for a residual that is undefined, also not one that is
  // constant far out.
  if (!std::isfinite(squared_norm)) return {squared_norm, 1.0, 0.0};
  return std::visit(
      [&](const auto& l) { return slop::Evaluate(l, squared_norm); }, loss);
}

}  // namespace loss_internal

GaussNewtonWeight EvaluateGaussNewtonWeight(const Loss& loss,
                                            double squared_norm, bool exact) {
  const LossValue rho = EvaluateLoss(loss, squared_norm);
  const double weight = Weight(loss);
  // rho.first is the curvature across r, and `along` the curvature along it.
  // For large residuals `along` is zero (Huber) or negative (Cauchy). Even a
  // small positive value makes the matrix nearly singular and steps far too
  // long: with a share of 0, robust bundle adjustments with Huber need several
  // times more steps. With 0.3 they need as many as in Ceres, which leaves out
  // every negative second term. Close to a solution the term makes convergence
  // faster, so it is not always left out.
  constexpr double kMinShare = 0.3;
  const double along = rho.first + 2.0 * rho.second * squared_norm;
  const bool keep = exact || along >= kMinShare * rho.first;
  return {weight * rho.first, keep ? 2.0 * weight * rho.second : 0.0};
}

bool LeavesOutSecond(const Loss& loss, double squared_norm) {
  return EvaluateGaussNewtonWeight(loss, squared_norm, true).second !=
         EvaluateGaussNewtonWeight(loss, squared_norm, false).second;
}

}  // namespace slop
