#include "bench/nlp/nlp_problem.h"

#include <algorithm>
#include <chrono>

namespace bench {
namespace {

// Adds its lifetime to `total`.
class Stopwatch {
 public:
  explicit Stopwatch(double* total) : total_(total) {}
  ~Stopwatch() {
    *total_ += std::chrono::duration<double>(Clock::now() - start_).count();
  }

 private:
  using Clock = std::chrono::steady_clock;
  double* total_;
  Clock::time_point start_ = Clock::now();
};

}  // namespace

bool NlpProblem::IsNew(const double* x, std::vector<double>* last) const {
  if (!last->empty() && std::equal(last->begin(), last->end(), x)) return false;
  last->assign(x, x + n_);
  return true;
}

double NlpProblem::Objective(const double* x) {
  const Stopwatch stopwatch(&seconds_);
  if (IsNew(x, &last_objective_)) ++counts_.objective;
  return EvalObjective(x);
}

void NlpProblem::Gradient(const double* x, double* gradient) {
  const Stopwatch stopwatch(&seconds_);
  if (IsNew(x, &last_gradient_)) ++counts_.gradient;
  EvalGradient(x, gradient);
}

void NlpProblem::Constraints(const double* x, double* values) {
  const Stopwatch stopwatch(&seconds_);
  if (m_ == 0) return;
  if (IsNew(x, &last_constraints_)) ++counts_.constraints;
  EvalConstraints(x, values);
}

void NlpProblem::Jacobian(const double* x, double* values) {
  const Stopwatch stopwatch(&seconds_);
  if (m_ == 0) return;
  if (IsNew(x, &last_jacobian_)) ++counts_.jacobian;
  EvalJacobian(x, values);
}

void NlpProblem::LagrangianHessian(const double* x, double objective_scale,
                                   const double* lambda, double* values) {
  const Stopwatch stopwatch(&seconds_);
  // Always counted: the multipliers may have changed even if x has not.
  ++counts_.hessian;
  EvalHessian(x, objective_scale, lambda, values);
}

}  // namespace bench
