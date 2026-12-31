// Small problems for tests.

#pragma once

#include <memory>
#include <utility>

#include "talweg/problem/nlp.h"

namespace talweg {

// Rosenbrock's function on a disk of radius sqrt(2), with solution (1, 1).
class DiskRosenbrock final : public Nlp {
 public:
  explicit DiskRosenbrock(MatrixLayout layout = DenseLayout{}) {
    structure_.num_variables = 2;
    structure_.constraints.push_back(
        {.name = "disk",
         .lower = Eigen::VectorXd::Constant(1, -kInfinity),
         .upper = Eigen::VectorXd::Constant(1, 2.0),
         .soft = {}});
    structure_.hessian = DerivativeSource::kAnalytic;
    structure_.layout = std::move(layout);
  }

  const NlpStructure& structure() const override { return structure_; }
  NlpStructure& mutable_structure() { return structure_; }

  void NewPoint(const ConstVectorRef& x) override {
    ++new_points;
    valley_ = x(1) - x(0) * x(0);  // Shared by all three methods.
  }

  double Objective(const ConstVectorRef& x, VectorRef* gradient) override {
    const double a = 1.0 - x(0);
    if (gradient != nullptr) {
      (*gradient)(0) = -2.0 * a - 400.0 * x(0) * valley_;
      (*gradient)(1) = 200.0 * valley_;
    }
    return a * a + 100.0 * valley_ * valley_;
  }

  void Constraints(const ConstVectorRef& x, VectorRef values,
                   MatrixRef* jacobian) override {
    values(0) = x(0) * x(0) + x(1) * x(1);
    if (jacobian != nullptr) {
      (*jacobian)(0, 0) = 2.0 * x(0);
      (*jacobian)(0, 1) = 2.0 * x(1);
    }
  }

  void LagrangianHessian(const ConstVectorRef& x, double objective_scale,
                         const ConstVectorRef& multipliers,
                         MatrixRef hessian) override {
    const double s = objective_scale;
    const double m = 2.0 * multipliers(0);
    hessian(0, 0) = s * (2.0 - 400.0 * valley_ + 800.0 * x(0) * x(0)) + m;
    hessian(1, 0) = s * -400.0 * x(0);
    hessian(1, 1) = s * 200.0 + m;
  }

  std::unique_ptr<Nlp> Clone() const override {
    return std::make_unique<DiskRosenbrock>(*this);
  }

  int new_points = 0;

 private:
  NlpStructure structure_;
  double valley_ = 0.0;
};

// Hock and Schittkowski's problem 71. From (1, 5, 5, 1) the solution is about
// (1, 4.743, 3.821, 1.379), with objective 17.0140173.
class Hs071 final : public Nlp {
 public:
  Hs071() {
    structure_.num_variables = 4;
    structure_.x_lower = Eigen::VectorXd::Constant(4, 1.0);
    structure_.x_upper = Eigen::VectorXd::Constant(4, 5.0);
    structure_.constraints.push_back(
        {.name = "product",
         .lower = Eigen::VectorXd::Constant(1, 25.0),
         .upper = Eigen::VectorXd::Constant(1, kInfinity),
         .soft = {}});
    structure_.constraints.push_back(
        {.name = "sphere",
         .lower = Eigen::VectorXd::Constant(1, 40.0),
         .upper = Eigen::VectorXd::Constant(1, 40.0),
         .soft = {}});
    structure_.hessian = DerivativeSource::kAnalytic;
  }

  const NlpStructure& structure() const override { return structure_; }
  NlpStructure& mutable_structure() { return structure_; }

  double Objective(const ConstVectorRef& x, VectorRef* gradient) override {
    const double sum = x[0] + x[1] + x[2];
    if (gradient != nullptr) {
      (*gradient) << x[3] * (x[0] + sum), x[0] * x[3], x[0] * x[3] + 1.0,
          x[0] * sum;
    }
    return x[0] * x[3] * sum + x[2];
  }

  void Constraints(const ConstVectorRef& x, VectorRef values,
                   MatrixRef* jacobian) override {
    values << x[0] * x[1] * x[2] * x[3], x.squaredNorm();
    if (jacobian != nullptr) {
      (*jacobian)(0, 0) = x[1] * x[2] * x[3];
      (*jacobian)(0, 1) = x[0] * x[2] * x[3];
      (*jacobian)(0, 2) = x[0] * x[1] * x[3];
      (*jacobian)(0, 3) = x[0] * x[1] * x[2];
      for (Index j = 0; j < 4; ++j) (*jacobian)(1, j) = 2.0 * x[j];
    }
  }

  void LagrangianHessian(const ConstVectorRef& x, double s,
                         const ConstVectorRef& w, MatrixRef h) override {
    h(0, 0) = s * 2.0 * x[3] + 2.0 * w[1];
    h(1, 0) = s * x[3] + w[0] * x[2] * x[3];
    h(2, 0) = s * x[3] + w[0] * x[1] * x[3];
    h(3, 0) = s * (2.0 * x[0] + x[1] + x[2]) + w[0] * x[1] * x[2];
    h(1, 1) = 2.0 * w[1];
    h(2, 1) = w[0] * x[0] * x[3];
    h(3, 1) = s * x[0] + w[0] * x[0] * x[2];
    h(2, 2) = 2.0 * w[1];
    h(3, 2) = s * x[0] + w[0] * x[0] * x[1];
    h(3, 3) = 2.0 * w[1];
  }

 private:
  NlpStructure structure_;
};

}  // namespace talweg
