// The only caller of user code.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "slop/core/stored_matrix.h"
#include "slop/core/thread_pool.h"
#include "slop/core/timing.h"
#include "slop/core/types.h"
#include "slop/problem/nlp.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/problem_info.h"
#include "slop/problem/stage.h"
#include "slop/problem/structure.h"

namespace slop {

// One evaluation is one call for the whole problem, however many stages it has.
// A call that also writes a derivative counts as the derivative only.
struct EvaluationCounts {
  int objective = 0;
  int gradient = 0;
  int residuals = 0;
  int residual_jacobian = 0;
  int constraints = 0;  // Includes dynamics.
  int jacobian = 0;
  int hessian = 0;
  // Points visited only to approximate a derivative, in none of the above. In a
  // control problem all stages are probed at once, so this is the count of the
  // stage that needs most.
  int finite_difference_probes = 0;
};

// Function values at a point, scaled.
struct Values {
  double objective = 0.0;  // f, with the residuals' losses.
  Eigen::VectorXd rows;    // c. Size num_rows.
};

// First derivatives at a point, scaled, by step coordinate.
struct Derivatives {
  Eigen::VectorXd gradient;  // Of f, with the residuals' losses.
  StoredMatrix jacobian;     // Of c.
  // Diagonal of the residuals' Gauss-Newton matrix. LM damping is made from it.
  // Zero without residuals.
  Eigen::VectorXd gauss_newton_diagonal;
};

struct HessianParts {
  // Multiplies the Hessian of f, the residuals' part included. Zero drops both.
  double objective = 1.0;
  bool dynamics = true;     // Use the weights of dynamics rows.
  bool constraints = true;  // Use the weights of all other rows.
  bool residuals = true;    // Use the residuals' own second derivatives.
};

enum class FiniteDifferenceScheme {
  kCentral,  // Two probes per derivative. Errors around 1e-10.
  kForward,  // One, with errors around 1e-8.
};

struct EvaluatorOptions {
  // Not owned, and used only during calls. Null means one thread. The results
  // do not depend on it.
  ThreadPool* pool = nullptr;
  // For first derivatives. Next to a bound both take one-sided differences, and
  // Hessians always do.
  FiniteDifferenceScheme differences = FiniteDifferenceScheme::kCentral;
  TimeLedger* ledger = nullptr;  // Not owned. Null turns timing off.
  // Whether equal bounds on a state after the first one make it `fixed`. If
  // not, they stay bounds, which a penalty can hold.
  bool fix_later_states = true;
};

// Turns an Nlp or OcpProblem into the problem described by ProblemInfo.
//
// Caching. Each user object remembers the last point it was given. The
// evaluator calls NewPoint exactly when the next evaluation is at a different
// point, compared bit by bit, or after StartSolve. That covers going back to an
// earlier point and finite-difference probes, so algorithms never think about
// it. In a control problem this holds for each stage on its own.
//
// Trial and current points. Values go to the caller, so it can keep those of
// several points. Derivatives and the Hessian exist once, inside the evaluator,
// for the last point passed to EvaluateDerivatives.
//
// Evaluate methods return false if any output is NaN or infinite. Outputs are
// then unspecified.
//
// Nothing here allocates after construction, apart from what user code does.
class Evaluator {
 public:
  virtual ~Evaluator() = default;

  const ProblemInfo& info() const { return info_; }
  const EvaluationCounts& counts() const { return counts_; }

  // What has changed about the problem that must not, such as its sizes. Empty
  // if nothing has. Call before StartSolve, which relies on it.
  virtual std::string FindChange() const = 0;

  // Starts a solve: resets the counts, forgets cached points, clears the
  // matrices, and reads bound values and the initial state again. Call before
  // anything below.
  virtual void StartSolve() = 0;

  // Sets the factors in info(), which start at 1 and are kept between solves.
  // They apply to everything returned from then on, so evaluate again after a
  // change. Positive, and one value per row group.
  void SetScaling(double objective, const ConstVectorRef& groups);

  // Sets info().step_size, which finite differences also use. Positive, one
  // value per step coordinate.
  virtual void SetStepSizes(const ConstVectorRef& sizes);

  // result = x (+) dx. `result` may be `x`.
  virtual void Integrate(const ConstVectorRef& x, const ConstVectorRef& dx,
                         VectorRef result) const = 0;
  // The step that leads from `from` to `to`.
  virtual void Difference(const ConstVectorRef& from, const ConstVectorRef& to,
                          VectorRef dx) const = 0;

  [[nodiscard]] virtual bool EvaluateValues(const ConstVectorRef& x,
                                            Values* values) = 0;

  // Fills derivatives().
  [[nodiscard]] virtual bool EvaluateDerivatives(const ConstVectorRef& x) = 0;

  // Fills hessian() at the point of the last EvaluateDerivatives with
  //
  //   parts.objective * Hessian(f) + sum_i weights[i] * Hessian(c_i)
  //
  // Each part that the problem does not supply is left out. Residuals enter as
  // sum_g w_g J_g' (rho' I + 2 rho'' r r') J_g. Groups that supply second
  // derivatives add w_g rho' sum_i r_i Hessian(r_i), if parts.residuals is on.
  // The others leave out the rho'' term where it would make their matrix
  // indefinite.
  //
  // With curved states, the weights of a dynamics row only reach the second
  // derivatives of the predicted state. Those of Difference are left out: they
  // couple x_k to x_{k+1}, where the layout has no place.
  [[nodiscard]] virtual bool EvaluateHessian(const HessianParts& parts,
                                             const ConstVectorRef& weights) = 0;

  // Whether the last EvaluateHessian added anything for residuals that
  // Gauss-Newton leaves out.
  bool has_residual_curvature() const { return has_residual_curvature_; }

  const Derivatives& derivatives() const { return derivatives_; }
  // Lower triangle. Quasi-Newton methods write here instead of calling
  // EvaluateHessian. Dense and OCP layouts then have a place for every entry
  // they need.
  const StoredMatrix& hessian() const { return hessian_; }
  StoredMatrix& mutable_hessian() { return hessian_; }

  // For rollouts, on an OcpProblem only: the next state predicted by stage k <
  // N, as a point. Reads only stage k's variables and the parameters from `x`,
  // so later stages need not be filled in. EvaluateValues at a point with the
  // same stage k reuses the result, so a rollout followed by EvaluateValues
  // costs one evaluation of the dynamics, and counts as one.
  [[nodiscard]] virtual bool PredictNextState(Index k, const ConstVectorRef& x,
                                              VectorRef next_state);

  // The first thing wrong with the bounds that StartSolve has read. Every
  // method and the convergence test rely on there being nothing.
  struct BoundsMistake {
    std::string message;      // Empty if there is none.
    bool infeasible = false;  // A lower bound is above its upper bound.
  };
  BoundsMistake CheckBounds() const;

  // Names a function or derivative that is NaN or infinite at `x`, and where.
  // Empty if there is none. For messages: evaluates everything again.
  std::string FindUndefined(const ConstVectorRef& x, bool with_hessian);

  // Tells user code about an accepted iterate.
  virtual void StepAccepted(const ConstVectorRef& x) = 0;

  // Puts user objects at `x`, for observers that read them.
  virtual void MoveTo(const ConstVectorRef& x) = 0;

  // Takes over the problem of `other`, if it has the same type and structure:
  // sizes, kinds of rows, and which bounds there are. Then matrices keep their
  // places, and everything that was built for this evaluator still fits.
  // Otherwise returns false and changes nothing. StartSolve comes next.
  virtual bool TakeProblem(Evaluator* /*other*/) { return false; }

  // The user's objects. Null if the problem is of the other type.
  virtual Nlp* nlp() { return nullptr; }
  virtual OcpProblem* ocp_problem() { return nullptr; }

 protected:
  ProblemInfo info_;
  EvaluationCounts counts_;
  Derivatives derivatives_;
  StoredMatrix hessian_;
  bool has_residual_curvature_ = false;

  // Bounds in the user's units. Whoever changes them calls UpdateRowBounds.
  Eigen::VectorXd unscaled_row_lower_;
  Eigen::VectorXd unscaled_row_upper_;
  void UpdateRowBounds();
  // How often SetScaling was called, and whether any row has a factor but 1.
  int num_scalings_ = 0;
  bool scales_rows_ = false;

  // What FindUndefined has to know about residuals after an evaluation. The
  // base class has the rest.
  struct ResidualsView {
    const std::vector<ResidualGroup>* groups = nullptr;
    Eigen::VectorXd values;
    const StoredMatrix* jacobian = nullptr;
    // The first stage whose cost is undefined, if that is known.
    Index stage = -1;
    bool dropped_values = false;  // See MatrixRef.
  };
  virtual ResidualsView ViewResiduals() const = 0;

  // Fills in info_ from the structure of the whole problem, after checking it.
  absl::Status SetUpInfo(const NlpStructure& structure);
  // Reads the values of all bounds again.
  void ReadBounds(const NlpStructure& structure);
  // Marks rows as free that only depend on fixed variables, once the Jacobian's
  // pattern is there.
  void MarkFreeRows();

 private:
  // Which bounds were there at first, by step coordinate and row.
  struct Presence {
    std::vector<unsigned char> lower;
    std::vector<unsigned char> upper;
  };
  Presence variables_;
  Presence rows_;
  std::vector<unsigned char> equality_;  // By row, those that are free too.

  absl::Status SetUpVariables(const NlpStructure& structure);
  absl::Status SetUpRows(const NlpStructure& structure);
};

// These validate the problem and allocate everything.
absl::StatusOr<std::unique_ptr<Evaluator>> MakeEvaluator(
    std::unique_ptr<Nlp> problem, const EvaluatorOptions& options);
absl::StatusOr<std::unique_ptr<Evaluator>> MakeEvaluator(
    OcpProblem problem, const EvaluatorOptions& options);
// Leaves the problem where it is unless it succeeds.
absl::StatusOr<std::unique_ptr<Evaluator>> MakeEvaluator(
    OcpProblem* problem, const EvaluatorOptions& options);

}  // namespace slop
