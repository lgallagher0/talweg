#pragma once

#include <chrono>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bench/ocp/compiled_ocp.h"

namespace bench {

struct OcpEvaluationCounts {
  int objective = 0;
  int gradient = 0;
  int constraints = 0;
  int jacobian = 0;
  int hessian = 0;
};

// Adds the time it is alive to a total, in seconds.
class ScopedTimer {
 public:
  // Null means not to read the clock.
  explicit ScopedTimer(double* total) : total_(total) {
    if (total_ != nullptr) start_ = std::chrono::steady_clock::now();
  }
  ~ScopedTimer() {
    if (total_ == nullptr) return;
    *total_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_)
            .count();
  }

 private:
  double* total_;
  std::chrono::steady_clock::time_point start_;
};

// A control problem as one sparse NLP, for general solvers and the checker.
//
// Variables:   x_0, u_0, x_1, u_1, ..., x_N, then the parameters.
// Constraints: for each stage, the gap f(x, u) - x_next (no gap on the last
//              stage), then the stage's own constraints.
//
// Fixed entries of the initial state are variables with equal bounds. Solution
// files use this order whatever the solver, with multipliers of
// L = f + lambda' c + z' x.
class FlatOcp {
 public:
  explicit FlatOcp(std::shared_ptr<const CompiledOcp> ocp);

  const CompiledOcp& ocp() const { return *ocp_; }

  int num_variables() const { return static_cast<int>(x_lower_.size()); }
  int num_constraints() const { return static_cast<int>(c_lower_.size()); }
  const std::vector<double>& x_lower() const { return x_lower_; }
  const std::vector<double>& x_upper() const { return x_upper_; }
  const std::vector<double>& x_start() const { return x_start_; }
  void set_x_start(std::vector<double> start) { x_start_ = std::move(start); }
  const std::vector<double>& c_lower() const { return c_lower_; }
  const std::vector<double>& c_upper() const { return c_upper_; }

  // Where a stage's variables and rows start.
  int state_offset(int k) const { return variables_[k]; }
  int control_offset(int k) const {
    return variables_[k] + ocp_->stage(k).num_states;
  }
  int parameter_offset() const { return variables_.back(); }
  int gap_offset(int k) const { return rows_[k]; }
  int constraint_offset(int k) const {
    return rows_[k] + (k < ocp_->horizon() ? ocp_->stage(k + 1).num_states : 0);
  }

  // Triplets. The Hessian is a lower triangle.
  const std::vector<int>& jacobian_rows() const { return jacobian_rows_; }
  const std::vector<int>& jacobian_cols() const { return jacobian_cols_; }
  const std::vector<int>& hessian_rows() const { return hessian_rows_; }
  const std::vector<int>& hessian_cols() const { return hessian_cols_; }

  double Objective(const double* x);
  void Gradient(const double* x, double* gradient);
  void Constraints(const double* x, double* c);
  void Jacobian(const double* x, double* values);
  void LagrangianHessian(const double* x, double objective_factor,
                         const double* lambda, double* values);

  // One stage's part of the Lagrangian Hessian, as a dense lower triangle in
  // state, control, parameter order. Null multipliers mean zero.
  void StageHessian(int k, double objective_factor, const double* x,
                    const double* u, const double* p,
                    const double* dynamics_multipliers,
                    const double* constraint_multipliers, double* hessian);

  // Leaves out the second derivatives of residuals.
  void set_gauss_newton(bool value) { gauss_newton_ = value; }

  const OcpEvaluationCounts& counts() const { return counts_; }
  double evaluation_seconds() const { return evaluation_seconds_; }

  // This object's copy of a stage's functions.
  StageFunctions& functions(int k) { return functions_[ocp_->kind(k)]; }

 private:
  int Column(int k, int local) const;

  std::shared_ptr<const CompiledOcp> ocp_;
  std::vector<StageFunctions> functions_;  // One per kind.
  std::vector<Pattern> hessian_patterns_;  // One per kind.
  std::vector<int> variables_, rows_;      // Offsets, one per stage and end.
  std::vector<double> x_lower_, x_upper_, x_start_, c_lower_, c_upper_;
  std::vector<int> jacobian_rows_, jacobian_cols_;
  std::vector<int> hessian_rows_, hessian_cols_;
  std::vector<double> values_, dense_, residuals_, stage_hessian_;
  bool gauss_newton_ = false;
  OcpEvaluationCounts counts_;
  double evaluation_seconds_ = 0.0;
};

}  // namespace bench
