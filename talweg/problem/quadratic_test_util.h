// A small problem for tests of whole solves.

#pragma once

#include <optional>
#include <string>

#include "talweg/problem/nlp.h"

namespace talweg {

// A quadratic program, so that tests can state all data in one line:
//   min x' Q x / 2 + q' x   s.t.  lower <= a_i' x + b_i x' x / 2 <= upper
class QuadraticNlp final : public Nlp {
 public:
  Eigen::MatrixXd Q, A;
  Eigen::VectorXd q, b;
  NlpStructure s;

  explicit QuadraticNlp(Index n)
      : Q(Eigen::MatrixXd::Zero(n, n)), q(Eigen::VectorXd::Zero(n)) {
    s.num_variables = n;
    s.hessian = DerivativeSource::kAnalytic;
  }
  void AddRow(const Eigen::VectorXd& a, double curvature, double lower,
              double upper, std::optional<Penalty> soft = {}) {
    A.conservativeResize(A.rows() + 1, q.size());
    A.bottomRows(1) = a.transpose();
    b.conservativeResize(b.size() + 1);
    b[b.size() - 1] = curvature;
    s.constraints.push_back({.name = "row" + std::to_string(b.size()),
                             .lower = Eigen::VectorXd::Constant(1, lower),
                             .upper = Eigen::VectorXd::Constant(1, upper),
                             .soft = soft});
  }

  const NlpStructure& structure() const override { return s; }
  double Objective(const ConstVectorRef& x, VectorRef* g) override {
    if (g != nullptr) *g = Q * x + q;
    return 0.5 * x.dot(Q * x) + q.dot(x);
  }
  void Constraints(const ConstVectorRef& x, VectorRef v,
                   MatrixRef* j) override {
    if (b.size() == 0) return;
    v = A * x + 0.5 * x.squaredNorm() * b;
    if (j != nullptr) j->dense() = A + b * x.transpose();
  }
  void LagrangianHessian(const ConstVectorRef&, double w,
                         const ConstVectorRef& y, MatrixRef h) override {
    Eigen::MatrixXd full = w * Q;
    if (b.size() > 0) full.diagonal().array() += y.dot(b);
    for (Index c = 0; c < full.cols(); ++c) {
      for (Index r = c; r < full.rows(); ++r) h(r, c) = full(r, c);
    }
  }
};

}  // namespace talweg
