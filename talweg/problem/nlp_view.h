#pragma once

#include <memory>
#include <utility>

#include "talweg/problem/nlp.h"

namespace talweg {

// Another problem with a different structure, such as other derivative sources.
// Internal.
class NlpView final : public Nlp {
 public:
  // `problem` is not owned.
  NlpView(Nlp* problem, NlpStructure structure)
      : problem_(problem), structure_(std::move(structure)) {}

  const NlpStructure& structure() const override { return structure_; }
  absl::Status Validate() const override { return problem_->Validate(); }
  void Residuals(const ConstVectorRef& x, VectorRef values,
                 MatrixRef* jacobian) override {
    problem_->Residuals(x, values, jacobian);
  }
  double Objective(const ConstVectorRef& x, VectorRef* gradient) override {
    return problem_->Objective(x, gradient);
  }
  void Constraints(const ConstVectorRef& x, VectorRef values,
                   MatrixRef* jacobian) override {
    problem_->Constraints(x, values, jacobian);
  }
  void LagrangianHessian(const ConstVectorRef& x, double objective_scale,
                         const ConstVectorRef& multipliers,
                         MatrixRef hessian) override {
    problem_->LagrangianHessian(x, objective_scale, multipliers, hessian);
  }
  void ResidualHessian(const ConstVectorRef& x, const ConstVectorRef& weights,
                       MatrixRef hessian) override {
    problem_->ResidualHessian(x, weights, hessian);
  }
  void NewPoint(const ConstVectorRef& x) override { problem_->NewPoint(x); }
  void StepAccepted(const ConstVectorRef& x) override {
    problem_->StepAccepted(x);
  }

 private:
  Nlp* problem_;
  NlpStructure structure_;
};

}  // namespace talweg
