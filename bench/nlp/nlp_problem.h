#pragma once

#include <memory>
#include <string>
#include <vector>

namespace bench {

// Evaluations a solver asked for. Asking again at the point last used for the
// same quantity is free, so caching inside a solver does not affect the count.
// Hessians always count, because they also depend on the multipliers.
struct EvaluationCounts {
  int objective = 0;
  int gradient = 0;
  int constraints = 0;
  int jacobian = 0;
  int hessian = 0;
};

// A benchmark problem, as every solver and the checker see it:
//
//   minimize f(x)  subject to  c_lower <= c(x) <= c_upper,
//                              x_lower <=  x   <= x_upper,
//
// with the Lagrangian L = f + lambda' c + z' x. A multiplier is positive when
// its upper bound is active. Infinite bounds are +-infinity. Has no dependency
// on talweg.
//
// Implementations fill the protected data and the five Eval functions. Counting
// and timing happen here, the same for all of them.
class NlpProblem {
 public:
  virtual ~NlpProblem() = default;

  const std::string& name() const { return name_; }
  int num_variables() const { return n_; }
  int num_constraints() const { return m_; }
  const std::vector<double>& x_start() const { return x_start_; }
  const std::vector<double>& x_lower() const { return x_lower_; }
  const std::vector<double>& x_upper() const { return x_upper_; }
  const std::vector<double>& c_lower() const { return c_lower_; }
  const std::vector<double>& c_upper() const { return c_upper_; }

  // Fixed sparsity patterns, zero based. Every (row, col) appears once. The
  // Hessian pattern holds the lower triangle.
  const std::vector<int>& jacobian_rows() const { return jacobian_.rows; }
  const std::vector<int>& jacobian_cols() const { return jacobian_.cols; }
  const std::vector<int>& hessian_rows() const { return hessian_.rows; }
  const std::vector<int>& hessian_cols() const { return hessian_.cols; }

  // Undefined values come back as NaN or infinity.
  double Objective(const double* x);
  void Gradient(const double* x, double* gradient);
  void Constraints(const double* x, double* values);
  // Values in the order of the Jacobian pattern.
  void Jacobian(const double* x, double* values);
  // Values of objective_scale * Hessian(f) + sum_i lambda[i] * Hessian(c_i),
  // in the order of the Hessian pattern.
  void LagrangianHessian(const double* x, double objective_scale,
                         const double* lambda, double* values);

  const EvaluationCounts& counts() const { return counts_; }
  // Spent in the five functions above. The same clock for every solver.
  double seconds() const { return seconds_; }

 protected:
  struct Pattern {
    std::vector<int> rows;
    std::vector<int> cols;
  };

  NlpProblem() = default;

  // Called with constraints only if there are any.
  virtual double EvalObjective(const double* x) = 0;
  virtual void EvalGradient(const double* x, double* gradient) = 0;
  virtual void EvalConstraints(const double* x, double* values) = 0;
  virtual void EvalJacobian(const double* x, double* values) = 0;
  virtual void EvalHessian(const double* x, double objective_scale,
                           const double* lambda, double* values) = 0;

  std::string name_;
  int n_ = 0;
  int m_ = 0;
  std::vector<double> x_start_, x_lower_, x_upper_, c_lower_, c_upper_;
  Pattern jacobian_;
  Pattern hessian_;

 private:
  bool IsNew(const double* x, std::vector<double>* last) const;

  EvaluationCounts counts_;
  double seconds_ = 0.0;
  std::vector<double> last_objective_, last_gradient_, last_constraints_,
      last_jacobian_;
};

// Opens a problem by name: `opf_...` is a power flow case (opf/opf_problem.h),
// anything else a compiled CUTEst problem. Returns null and sets `error` on
// failure. One problem per process; see CutestProblem.
std::unique_ptr<NlpProblem> OpenProblem(const std::string& name,
                                        std::string* error);

}  // namespace bench
