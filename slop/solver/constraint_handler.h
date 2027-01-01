#pragma once

#include <vector>

#include "slop/linalg/kkt.h"
#include "slop/problem/evaluator.h"
#include "slop/problem/problem_info.h"
#include "slop/problem/trajectory.h"
#include "slop/solver/config.h"
#include "slop/solver/iterate.h"

namespace slop {

// Who takes care of a row's residual r = c - slack - above + below.
enum class RowMethod : unsigned char {
  kFree,                 // Nobody. The row is inactive.
  kExact,                // r = 0 is imposed. |r| counts as infeasibility.
  kPenalized,            // weight * |r| is part of phi. The QP step models it.
  kAugmentedLagrangian,  // rho / 2 * (r + lambda_e / rho)^2 is part of phi.
};

// How the inner problem treats one row. Fixed for a solve.
struct RowTreatment {
  RowMethod method = RowMethod::kExact;
  bool barrier = false;  // `slack` is a variable with a logarithmic barrier.
  bool elastic = false;  // So are `above` and `below`, at cost `weight` each.
  double weight = 0.0;   // For kPenalized and elastic.

  // Augmented Lagrangian only. A soft L2 row keeps rho at its weight and
  // lambda_e at zero for good. A soft L1 row never lets a multiplier exceed
  // its weight.
  double fixed_penalty = 0.0;  // 0 means rho may change.
  double multiplier_limit = kInfinity;
};

// Turns the config and the soft constraints into one treatment per row:
//
//   equality, dynamics    their setting; initial rows are always exact
//   inequality            Barrier: `barrier`, with the method of equalities
//                         otherwise its own setting
//   soft L2               kAugmentedLagrangian with a fixed penalty. Never
//                         `barrier`: the penalty is smooth, and a slack's gap
//                         at the final mu would put an error of up to
//                         sqrt(weight * mu) into the multiplier
//   soft L1               with a barrier on inequalities: `elastic`
//                         with exact inequalities: kPenalized
//                         otherwise: kAugmentedLagrangian with a limit
//   free                  kFree
std::vector<RowTreatment> AssignTreatments(const ProblemInfo& info,
                                           const SolverConfig& config);
// The same into an earlier answer. Does not allocate.
void AssignTreatments(const ProblemInfo& info, const SolverConfig& config,
                      std::vector<RowTreatment>* treatments);

// One method's share of the inner problem: a barrier, an augmented Lagrangian,
// restoration's elastics or its objective. Formulation adds the shares up, so
// each method writes only its own terms, and only touches the rows, bounds and
// Iterate fields that are its own.
//
// Parameters such as mu and rho are constant between two calls of Update.
class ConstraintHandler {
 public:
  virtual ~ConstraintHandler() = default;

  // Called between solves when the scaling changed, and with it the values of
  // `weight`, `fixed_penalty` and `multiplier_limit`. Zeros and infinities
  // stay, as does the rest of each treatment.
  virtual void SetWeights(const std::vector<RowTreatment>& /*treatments*/) {}

  // A solve starts with these calls, before and after the first evaluation.
  //
  // First: moves x where the method needs it, such as inside the bounds. `warm`
  // is that of Initialize.
  virtual void PreparePoint(const Trajectory* /*warm*/, Iterate* /*iterate*/) {}
  // Second: sets its parameters and its fields of `iterate`, such as slacks
  // inside their bounds. `warm` holds the parameters of an earlier solve, and
  // nothing else, or is null. Those that it lacks are zero. In a warm start,
  // lambda, z_lower and z_upper hold earlier values, scaled; otherwise all
  // multipliers are zero, and the solver may estimate lambda afterwards.
  virtual void Initialize(const Trajectory* warm, const Values& values,
                          Iterate* iterate) = 0;

  // Third, once derivatives at the start are known: may choose parameters by
  // them. `warm` is that of Initialize.
  virtual void ChooseParameters(const Trajectory* /*warm*/,
                                const Derivatives& /*derivatives*/) {}

  // Sets the slacks that follow from x, after an evaluation at iterate->x. Not
  // for barrier slacks, which move with the step.
  virtual void UpdateSlacks(const Values& /*values*/,
                            Iterate* /*iterate*/) const {}

  // Multiplies the objective f. Only restoration changes it, to 0.
  virtual double objective_weight() const { return 1.0; }

  // Changes the weights of the constraint Hessians, which start as lambda. An
  // augmented Lagrangian uses rho * (r + lambda_e / rho).
  virtual void SetHessianWeights(const Iterate& /*iterate*/,
                                 const Values& /*values*/,
                                 VectorRef /*weights*/) const {}

  // Adds its terms to phi.
  virtual void AddMeasures(const Iterate& iterate, const Values& values,
                           Measures* measures) const = 0;

  // Adds its terms to the KKT system and right-hand side, after eliminating its
  // own variables. On entry
  //   diagonal, d      zero
  //   kinds            kExact, or kInactive for free rows
  //   rhs, first part  -(objective_weight * grad f + J' lambda)
  //   rhs, second part -r, or -lambda for free rows
  // `system` is null if only the right-hand side is needed, for a second-order
  // correction. `values` may then hold corrected rows instead of c(x).
  //
  // For example, a barrier on a slack in [l, u] has D = 1 / Sigma, where
  // Sigma = z_l / (s - l) + z_u / (u - s). It adds D to d and D * g to the
  // row's rhs, where g = lambda + mu / (s - l) - mu / (u - s).
  virtual void AddKkt(const Iterate& iterate, const Values& values,
                      KktSystem* system, VectorRef rhs) const = 0;

  // For terms with kinks, such as an inequality that may switch on. Decides
  // again on which side of each kink the linear system should be, now from
  // where the full `step` would lead to first order. From then on AddKkt and
  // CompleteStep use these sides, until a call with a null `step` goes back to
  // those of the current point. Returns whether anything changed. Repeating
  // this until nothing does minimizes the model of the inner problem.
  virtual bool PlanActiveSet(const Iterate& /*iterate*/,
                             const Values& /*values*/, const Step* /*step*/) {
    return false;
  }

  // Fills its fields of `step`, given dx, lambda and jacobian_dx. Adds the
  // derivatives of its terms along the step to step->model, and lowers
  // max_primal and max_dual as needed.
  virtual void CompleteStep(const Iterate& iterate, const Values& values,
                            Step* step) const = 0;

  // Called on every accepted point, before derivatives are evaluated there. May
  // correct multipliers with a z in their name, but nothing else in `iterate`.
  // May also change phi a little: the point is measured again afterwards.
  virtual void StepAccepted(const Values& /*values*/, Iterate* /*iterate*/) {}

  // If the current inner problem is solved well enough, moves on to the next:
  // lowers mu, raises rho, or updates lambda_e. Returns whether anything
  // changed. Called once per iteration, after the convergence test failed.
  // `gradient` is that of the original Lagrangian,
  //   objective_weight * grad f + J' lambda + z_upper - z_lower.
  virtual bool Update(const ConstVectorRef& /*gradient*/,
                      const Values& /*values*/, Iterate* /*iterate*/) {
    return false;
  }

  // For logs and warm starts: sets `barrier`, or its groups' `penalties`, which
  // has the right size already. Values are those of the scaled problem.
  virtual void SaveParameters(Trajectory* /*trajectory*/) const {}

  // Of its rows and bounds, in the units of SaveParameters. 0 without any.
  virtual double LargestPenalty() const { return 0.0; }
};

}  // namespace slop
