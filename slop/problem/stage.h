#pragma once

#include <memory>

#include "absl/status/status.h"
#include "slop/core/matrix_ref.h"
#include "slop/core/types.h"
#include "slop/problem/structure.h"

namespace slop {

struct StagePoint {
  Index index;  // Position in the horizon.
  ConstVectorRef x;
  ConstVectorRef u;
  ConstVectorRef parameters;
};

struct StageMultipliers {
  double cost_scale;        // Zero means the cost Hessian is not needed.
  ConstVectorRef dynamics;  // Empty means not needed, here and below.
  ConstVectorRef constraints;
};

// One time step of a control problem. The rules for outputs are those of Nlp.
//
// Jacobian columns, and Hessian rows and columns, are ordered state, control,
// parameters. State columns are steps on the manifold. Every matrix is a dense
// block, so `jacobian->dense()` works.
//
// A stage object is used by one thread at a time. With SolverConfig::threads
// above 1, different stages run at once, so what they share must be read-only.
class Stage {
 public:
  virtual ~Stage() = default;

  // As for Nlp: the same object each time, where only the values of finite
  // bounds may change, and equal bounds must stay equal.
  virtual const StageStructure& structure() const = 0;

  // Called once, before anything but structure(). An error is returned from
  // Solver::Create.
  virtual absl::Status Validate() const { return absl::OkStatus(); }

  // Called before the first evaluation at each new point.
  virtual void NewPoint(const StagePoint& /*at*/) {}

  // Writes r(x, u). The library applies each group's loss.
  virtual void Residuals(const StagePoint& /*at*/, VectorRef /*values*/,
                         MatrixRef* /*jacobian*/) {}

  // Returns any cost that is not a residual.
  virtual double Cost(const StagePoint& /*at*/, VectorRef* /*gradient*/) {
    return 0.0;
  }

  // Writes the predicted next state, as a point on `next_state`. Jacobian rows
  // are steps at that predicted point.
  virtual void Dynamics(const StagePoint& /*at*/, VectorRef /*next_state*/,
                        MatrixRef* /*jacobian*/) {}

  virtual void Constraints(const StagePoint& /*at*/, VectorRef /*values*/,
                           MatrixRef* /*jacobian*/) {}

  // Writes the lower triangle of the weighted sum of second derivatives of
  // Cost, Dynamics and Constraints. Parts with empty weights are not needed.
  virtual void LagrangianHessian(const StagePoint& /*at*/,
                                 const StageMultipliers& /*multipliers*/,
                                 MatrixRef /*hessian*/) {}

  // Writes the lower triangle of sum_i weights[i] * Hessian(r_i), as
  // Nlp::ResidualHessian does.
  virtual void ResidualHessian(const StagePoint& /*at*/,
                               const ConstVectorRef& /*weights*/,
                               MatrixRef /*hessian*/) {}

  // Called once per accepted iteration.
  virtual void StepAccepted(const StagePoint& /*at*/) {}

  // Returns an independent copy. Each position in the horizon gets its own.
  virtual std::unique_ptr<Stage> Clone() const = 0;
};

}  // namespace slop
