// A dense problem made of functions, for tests.

#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "talweg/problem/nlp.h"

namespace talweg {

struct FunctionNlp final : public Nlp {
  explicit FunctionNlp(Index num_variables) {
    layout.num_variables = num_variables;
  }

  void AddResidual(Index size, Loss loss = LeastSquares{}) {
    layout.residuals.push_back(
        {.name = "residual", .size = size, .loss = loss});
  }
  void AddConstraint(const std::string& name, Index size, double lower,
                     double upper, std::optional<Penalty> soft = {}) {
    layout.constraints.push_back(
        {.name = name,
         .lower = Eigen::VectorXd::Constant(size, lower),
         .upper = Eigen::VectorXd::Constant(size, upper),
         .soft = std::move(soft)});
  }

  const NlpStructure& structure() const override { return layout; }
  double Objective(const ConstVectorRef& x, VectorRef* g) override {
    return objective ? objective(x, g) : Nlp::Objective(x, g);
  }
  void Residuals(const ConstVectorRef& x, VectorRef r, MatrixRef* j) override {
    if (residuals) residuals(x, r, j);
  }
  void Constraints(const ConstVectorRef& x, VectorRef c,
                   MatrixRef* j) override {
    if (constraints) constraints(x, c, j);
  }
  void LagrangianHessian(const ConstVectorRef& x, double s,
                         const ConstVectorRef& w, MatrixRef h) override {
    if (hessian) hessian(x, s, w, h);
  }
  std::unique_ptr<Nlp> Clone() const override {
    return std::make_unique<FunctionNlp>(*this);
  }

  NlpStructure layout;
  std::function<double(const ConstVectorRef&, VectorRef*)> objective;
  std::function<void(const ConstVectorRef&, VectorRef, MatrixRef*)> residuals;
  std::function<void(const ConstVectorRef&, VectorRef, MatrixRef*)> constraints;
  // Set layout.hessian too.
  std::function<void(const ConstVectorRef&, double, const ConstVectorRef&,
                     MatrixRef)>
      hessian;
};

}  // namespace talweg
