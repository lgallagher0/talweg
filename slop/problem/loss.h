// Losses on residuals and penalties on constraints. Both are part of the
// problem: changing them changes the solution.

#pragma once

#include <memory>
#include <variant>

namespace slop {

// A residual group r adds 1/2 * weight * rho(|r|^2) to the objective. Weights
// are zero or more. delta is positive, and finite for Cauchy and Tukey. With
// s = |r|^2 and d = delta:

// rho(s) = s
struct LeastSquares {
  double weight = 1.0;
};

// rho(s) = s if s <= d^2, else 2 d sqrt(s) - d^2
struct Huber {
  double delta = 1.0;
  double weight = 1.0;
};

// rho(s) = d^2 log(1 + s / d^2)
struct Cauchy {
  double delta = 1.0;
  double weight = 1.0;
};

// rho(s) = d^2 / 3 * (1 - (1 - s / d^2)^3) if s <= d^2, else d^2 / 3
struct Tukey {
  double delta = 1.0;
  double weight = 1.0;
};

struct LossValue {
  double value = 0.0;   // rho(s)
  double first = 0.0;   // rho'(s)
  double second = 0.0;  // rho''(s)
};

// Any other loss, such as an adapted ceres::LossFunction. Must be safe to call
// from several threads.
class LossFunction {
 public:
  virtual ~LossFunction() = default;
  virtual LossValue Evaluate(double squared_norm) const = 0;
};

struct CustomLoss {
  std::shared_ptr<const LossFunction> function;
  double weight = 1.0;
};

using Loss = std::variant<LeastSquares, Huber, Cauchy, Tukey, CustomLoss>;

namespace loss_internal {
double Weight(const Loss& loss);
LossValue Evaluate(const Loss& loss, double squared_norm);
}  // namespace loss_internal

// Plain least squares is so common, and so little work, that it is inlined.
inline double Weight(const Loss& loss) {
  const auto* plain = std::get_if<LeastSquares>(&loss);
  return plain != nullptr ? plain->weight : loss_internal::Weight(loss);
}
// Leaves the weight out.
inline LossValue EvaluateLoss(const Loss& loss, double squared_norm) {
  if (std::holds_alternative<LeastSquares>(loss)) {
    return {squared_norm, 1.0, 0.0};
  }
  return loss_internal::Evaluate(loss, squared_norm);
}

// weight * (first * I + 2 * second * r r'), the matrix W in a residual group's
// Gauss-Newton matrix J' W J. With the weight included.
struct GaussNewtonWeight {
  double first = 0.0;
  double second = 0.0;  // Includes the factor 2.
};
// Leaves out the second term where it would make W indefinite, unless `exact`.
GaussNewtonWeight EvaluateGaussNewtonWeight(const Loss& loss,
                                            double squared_norm,
                                            bool exact = false);
// Whether `exact` matters there.
bool LeavesOutSecond(const Loss& loss, double squared_norm);

// A soft constraint adds one of these to the objective, where v is the signed
// distance from c_i(x) to [lower_i, upper_i].

// weight * sum_i |v_i|
struct L1Penalty {
  double weight = 1.0;
};

// weight / 2 * sum_i v_i^2
struct L2Penalty {
  double weight = 1.0;
};

using Penalty = std::variant<L1Penalty, L2Penalty>;

}  // namespace slop
