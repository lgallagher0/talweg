#pragma once

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bench/nlp/nlp_problem.h"
#include "talweg/problem/nlp.h"

namespace bench {

// A benchmark problem as a talweg problem. Header only, so that the checker's
// libraries never depend on talweg. Every row is its own constraint group.
//
//   std::string error;
//   auto problem = bench::OpenProblem("hs071", &error);
//   auto nlp = std::make_unique<bench::TalwegNlp>(std::move(problem));
//
// One problem per process; see OpenProblem.
class TalwegNlp final : public talweg::Nlp {
 public:
  explicit TalwegNlp(std::shared_ptr<NlpProblem> problem, bool dense = false)
      : problem_(std::move(problem)), dense_(dense) {
    const NlpProblem& p = *problem_;
    structure_.num_variables = p.num_variables();
    structure_.x_lower = ToEigen(p.x_lower());
    structure_.x_upper = ToEigen(p.x_upper());
    for (int i = 0; i < p.num_constraints(); ++i) {
      talweg::ConstraintGroup group;
      group.name = "c" + std::to_string(i);
      group.lower = Eigen::VectorXd::Constant(1, p.c_lower()[i]);
      group.upper = Eigen::VectorXd::Constant(1, p.c_upper()[i]);
      structure_.constraints.push_back(std::move(group));
    }
    structure_.hessian = talweg::DerivativeSource::kAnalytic;
    if (!dense_) {
      talweg::SparseLayout layout;
      layout.jacobian = Pattern(p.jacobian_rows(), p.jacobian_cols());
      layout.hessian = Pattern(p.hessian_rows(), p.hessian_cols());
      structure_.layout = std::move(layout);
    }
    jacobian_values_.resize(p.jacobian_rows().size());
    hessian_values_.resize(p.hessian_rows().size());
  }

  Eigen::VectorXd start() const { return ToEigen(problem_->x_start()); }

  const talweg::NlpStructure& structure() const override { return structure_; }

  double Objective(const talweg::ConstVectorRef& x,
                   talweg::VectorRef* gradient) override {
    if (gradient != nullptr) problem_->Gradient(x.data(), gradient->data());
    return problem_->Objective(x.data());
  }

  void Constraints(const talweg::ConstVectorRef& x, talweg::VectorRef values,
                   talweg::MatrixRef* jacobian) override {
    problem_->Constraints(x.data(), values.data());
    if (jacobian == nullptr) return;
    problem_->Jacobian(x.data(), jacobian_values_.data());
    Write(jacobian_values_, problem_->jacobian_rows(),
          problem_->jacobian_cols(), *jacobian);
  }

  void LagrangianHessian(const talweg::ConstVectorRef& x,
                         double objective_scale,
                         const talweg::ConstVectorRef& multipliers,
                         talweg::MatrixRef hessian) override {
    problem_->LagrangianHessian(x.data(), objective_scale, multipliers.data(),
                                hessian_values_.data());
    Write(hessian_values_, problem_->hessian_rows(), problem_->hessian_cols(),
          hessian);
  }

 private:
  static Eigen::VectorXd ToEigen(const std::vector<double>& v) {
    return Eigen::Map<const Eigen::VectorXd>(v.data(), v.size());
  }

  static talweg::SparsityPattern Pattern(const std::vector<int>& rows,
                                         const std::vector<int>& cols) {
    talweg::SparsityPattern pattern;
    for (size_t k = 0; k < rows.size(); ++k) {
      pattern.nonzeros.push_back({rows[k], cols[k]});
    }
    return pattern;
  }

  // Each (row, col) appears once, so assignment is enough.
  static void Write(const std::vector<double>& values,
                    const std::vector<int>& rows, const std::vector<int>& cols,
                    talweg::MatrixRef matrix) {
    if (matrix.is_dense()) {
      for (size_t k = 0; k < values.size(); ++k) {
        matrix(rows[k], cols[k]) = values[k];
      }
    } else {
      std::copy(values.begin(), values.end(), matrix.values().begin());
    }
  }

  std::shared_ptr<NlpProblem> problem_;
  bool dense_;
  talweg::NlpStructure structure_;
  std::vector<double> jacobian_values_;
  std::vector<double> hessian_values_;
};

}  // namespace bench
