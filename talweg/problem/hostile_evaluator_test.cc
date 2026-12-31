// Inputs chosen to break the evaluators.

#include <cmath>
#include <memory>
#include <utility>

#include "gtest/gtest.h"
#include "talweg/problem/evaluator.h"

namespace talweg {
namespace {

// f = sqrt(1 - x0) + x0 x1^2, c0 = x0^2 x1, c1 = sqrt(1 - x0) x1, with x0 <= 1.
// Undefined for x0 > 1. The sparse patterns list entries twice.
class Edge final : public Nlp {
 public:
  explicit Edge(bool sparse) {
    structure_.num_variables = 2;
    structure_.x_lower = Eigen::Vector2d(-kInfinity, -kInfinity);
    structure_.x_upper = Eigen::Vector2d(1.0, kInfinity);
    for (const char* name : {"a", "b"}) {
      structure_.constraints.push_back({.name = name,
                                        .lower = Eigen::VectorXd::Zero(1),
                                        .upper = Eigen::VectorXd::Ones(1),
                                        .soft = {}});
    }
    structure_.constraints[1].jacobian = DerivativeSource::kFiniteDifference;
    structure_.constraints[1].hessian = DerivativeSource::kFiniteDifference;
    structure_.hessian = DerivativeSource::kAnalytic;
    structure_.objective_hessian = DerivativeSource::kFiniteDifference;
    structure_.gradient = DerivativeSource::kFiniteDifference;
    if (sparse) {
      structure_.layout = SparseLayout{
          .jacobian = {{{1, 0}, {0, 0}, {0, 1}, {0, 0}, {1, 1}, {1, 0}}},
          .residual_jacobian = {},
          .hessian = {{{1, 0}, {0, 0}, {1, 1}, {1, 0}, {0, 0}}}};
    }
  }
  const NlpStructure& structure() const override { return structure_; }

  double Objective(const ConstVectorRef& x, VectorRef* gradient) override {
    EXPECT_EQ(gradient, nullptr);
    return std::sqrt(1.0 - x[0]) + x[0] * x[1] * x[1];
  }
  void Constraints(const ConstVectorRef& x, VectorRef values,
                   MatrixRef* jacobian) override {
    values << x[0] * x[0] * x[1], std::sqrt(1.0 - x[0]) * x[1];
    if (jacobian == nullptr) return;
    (*jacobian)(0, 0) = 2.0 * x[0] * x[1];
    (*jacobian)(0, 1) = x[0] * x[0];
    // Must be ignored.
    (*jacobian)(1, 0) = std::nan("");
    (*jacobian)(1, 1) = 1e9;
  }
  void LagrangianHessian(const ConstVectorRef& x, double scale,
                         const ConstVectorRef& w, MatrixRef h) override {
    EXPECT_EQ(scale, 0.0);
    EXPECT_EQ(w[1], 0.0);
    h(0, 0) = 2.0 * w[0] * x[1];
    h(1, 0) = 2.0 * w[0] * x[0];
  }

 private:
  NlpStructure structure_;
};

TEST(HostileEvaluatorTest, DuplicateEntriesWithMixedSourcesAndScales) {
  for (const bool sparse : {false, true}) {
    auto evaluator = *MakeEvaluator(std::make_unique<Edge>(sparse), {});
    evaluator->StartSolve();
    evaluator->SetScaling(3.0, Eigen::Vector2d(0.5, 7.0));
    const double a = -0.7, b = 1.3, s = std::sqrt(1.0 - a);
    // Twice, since matrices keep their values.
    for (int k = 0; k < 2; ++k) {
      ASSERT_TRUE(evaluator->EvaluateDerivatives(Eigen::Vector2d(a, b)));
      ASSERT_TRUE(evaluator->EvaluateHessian({}, Eigen::Vector2d(2.0, -1.0)));
    }
    Eigen::Matrix2d jacobian;
    jacobian << 0.5 * 2.0 * a * b, 0.5 * a * a, 7.0 * -0.5 / s * b, 7.0 * s;
    EXPECT_LT((evaluator->derivatives().jacobian.ToDense() - jacobian).norm(),
              1e-7);
    // Weights 3 on f, 2 * 0.5 on c0 and -7 on c1.
    const double second = -0.25 / (s * s * s);
    Eigen::Matrix2d hessian;
    hessian(0, 0) = 3.0 * second + 2.0 * b - 7.0 * second * b;
    hessian(1, 0) = 3.0 * 2.0 * b + 2.0 * a - 7.0 * -0.5 / s;
    hessian(0, 1) = hessian(1, 0);
    hessian(1, 1) = 3.0 * 2.0 * a;
    EXPECT_LT((evaluator->hessian().ToDense() - hessian).norm(), 1e-2)
        << evaluator->hessian().ToDense() << "\n\n"
        << hessian;
  }
}

}  // namespace
}  // namespace talweg
