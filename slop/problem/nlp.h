#pragma once

#include <memory>

#include "absl/status/status.h"
#include "slop/core/matrix_ref.h"
#include "slop/core/types.h"
#include "slop/problem/structure.h"

namespace slop {

class ThreadPool;

// minimize   f(x) + sum_g 1/2 * weight_g * loss_g(|r_g(x)|^2)
// subject to c_lower <= c(x) <= c_upper
//            x_lower <=  x   <= x_upper
//
// - A null output means "not needed now".
// - Writing NaN or infinity means "undefined here". The solver then shortens
//   the step.
// - Jacobians start at zero and are not cleared between calls. Write every one
//   of the entries that can be nonzero, every time. Gradients and Hessians are
//   cleared before every call, so terms can be added up.
// - Derivatives are with respect to steps, which are points unless there is a
//   manifold.
class Nlp {
 public:
  virtual ~Nlp() = default;

  // Must return the same object, unchanged, for the life of the problem, except
  // for the values of finite bounds, which may change between solves. Bounds
  // that are equal at first must stay equal.
  virtual const NlpStructure& structure() const = 0;

  // Called once, before anything but structure(). An error is returned from
  // Solver::Create.
  virtual absl::Status Validate() const { return absl::OkStatus(); }

  // Writes r(x), and its Jacobian if `jacobian` is not null. The library
  // applies each group's loss and adds the result to the objective.
  virtual void Residuals(const ConstVectorRef& /*x*/, VectorRef /*values*/,
                         MatrixRef* /*jacobian*/) {}

  // Returns f(x), the part of the objective that is not a residual. Writes the
  // gradient if `gradient` is not null.
  virtual double Objective(const ConstVectorRef& /*x*/,
                           VectorRef* /*gradient*/) {
    return 0.0;
  }

  // Writes c(x), and its Jacobian if `jacobian` is not null.
  virtual void Constraints(const ConstVectorRef& /*x*/, VectorRef /*values*/,
                           MatrixRef* /*jacobian*/) {}

  // Writes the lower triangle of
  //   objective_scale * Hessian(f) + sum_i multipliers[i] * Hessian(c_i).
  // Leaves out the residuals: see ResidualHessian.
  virtual void LagrangianHessian(const ConstVectorRef& /*x*/,
                                 double /*objective_scale*/,
                                 const ConstVectorRef& /*multipliers*/,
                                 MatrixRef /*hessian*/) {}

  // Writes the lower triangle of sum_i weights[i] * Hessian(r_i). Called if the
  // structure has a source for it, and only then does the library leave
  // Gauss-Newton. It chooses the weights, which include the losses, and adds
  // the Gauss-Newton part itself.
  virtual void ResidualHessian(const ConstVectorRef& /*x*/,
                               const ConstVectorRef& /*weights*/,
                               MatrixRef /*hessian*/) {}

  // Offers threads for loops inside the functions above. Called at most once,
  // before any of them. The pool outlives all calls, and results must not
  // depend on it. A clone starts without one.
  virtual void UseThreads(ThreadPool* /*pool*/) {}

  // Called before the first evaluation at each new x.
  virtual void NewPoint(const ConstVectorRef& /*x*/) {}

  // Called once per accepted iteration.
  virtual void StepAccepted(const ConstVectorRef& /*x*/) {}

  // Returns an independent copy, or null if there is none.
  virtual std::unique_ptr<Nlp> Clone() const { return nullptr; }
};

}  // namespace slop
