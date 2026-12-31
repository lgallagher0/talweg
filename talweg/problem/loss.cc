#include "talweg/problem/loss.h"

#include <cmath>

namespace talweg {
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
  const double t = 1.0 - s / b;
  return {b / 3.0 * (1.0 - t * t * t), t * t, -2.0 * t / b};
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
  return std::visit(
      [&](const auto& l) { return talweg::Evaluate(l, squared_norm); }, loss);
}

}  // namespace loss_internal

GaussNewtonWeight EvaluateGaussNewtonWeight(const Loss& loss,
                                            double squared_norm, bool exact) {
  const LossValue rho = EvaluateLoss(loss, squared_norm);
  const double weight = Weight(loss);
  // rho.first is the curvature across r, and this the curvature along it. Far
  // out it is zero (Huber) or negative (Cauchy), and leaving out the second
  // term is better. That also holds a little before: steps get far too long,
  // and points without curvature make the matrix nearly singular. With 0.3,
  // robust bundle adjustments and pose graphs take as many steps as with Ceres,
  // which leaves out every negative second term. With 0, Huber took up to 5
  // times more. Close to a solution the term makes convergence faster.
  constexpr double kMinShare = 0.3;
  const double along = rho.first + 2.0 * rho.second * squared_norm;
  const bool keep = exact || along >= kMinShare * rho.first;
  return {weight * rho.first, keep ? 2.0 * weight * rho.second : 0.0};
}

bool LeavesOutSecond(const Loss& loss, double squared_norm) {
  return EvaluateGaussNewtonWeight(loss, squared_norm, true).second !=
         EvaluateGaussNewtonWeight(loss, squared_norm, false).second;
}

}  // namespace talweg
