#pragma once

#include <memory>
#include <vector>

#include "talweg/linalg/kkt.h"
#include "talweg/problem/evaluator.h"
#include "talweg/problem/problem_info.h"
#include "talweg/problem/trajectory.h"
#include "talweg/solver/constraint_handler.h"
#include "talweg/solver/iterate.h"

namespace talweg {

// The model's Hessian, without shift or damping: the sum of its parts.
struct HessianView {
  const StoredMatrix* matrix = nullptr;  // Null means zero.
  const LowRankUpdate* low_rank = nullptr;
  double identity = 0.0;  // Times I. Goes in KktSystem::diagonal. For L-BFGS.
};

// The inner problem that iterations work on: the original problem, plus what
// each ConstraintHandler adds. With no handlers it is the problem as an exact
// method sees it. Restoration is another Formulation of the same problem.
//
// It owns the parts that do not depend on the method: residuals of all rows,
// theta, kPenalized rows, free rows, fixed variables, and projected slacks.
class Formulation {
 public:
  // `info` must outlive this.
  Formulation(const ProblemInfo* info, std::vector<RowTreatment> treatments,
              std::vector<std::unique_ptr<ConstraintHandler>> handlers);

  const ProblemInfo& info() const { return *info_; }
  const std::vector<RowTreatment>& treatments() const { return treatments_; }

  // Call this when the evaluator's scaling changed.
  void ScalingChanged(const SolverConfig& config);
  void ConfigChanged(const SolverConfig& config);

  // The start of a solve. See ConstraintHandler. The first also puts fixed
  // variables at their value. The second includes UpdateSlacks.
  void PreparePoint(const Trajectory* warm, Iterate* iterate);
  void Initialize(const Trajectory* warm, const Values& values,
                  Iterate* iterate);
  // After the first derivatives, at the same point.
  void ChooseParameters(const Trajectory* warm, const Values& values,
                        const Derivatives& derivatives, Iterate* iterate);

  // After an evaluation at iterate->x.
  void UpdateSlacks(const Values& values, Iterate* iterate) const;
  Measures Measure(const Iterate& iterate, const Values& values) const;

  double objective_weight() const;
  void HessianWeights(const Iterate& iterate, const Values& values,
                      VectorRef weights) const;

  // The Newton system of the inner problem, except for the matrices, and its
  // right-hand side. Unknowns are dx and the change of lambda. `system` may be
  // null: see ConstraintHandler::AddKkt.
  void BuildKkt(const Iterate& iterate, const Values& values,
                const Derivatives& derivatives, KktSystem* system,
                VectorRef rhs) const;

  // See ConstraintHandler. If this returns true, build the system again.
  bool PlanActiveSet(const Iterate& iterate, const Values& values,
                     const Step* step);

  // Turns dx and step->lambda into a full step. Every kind of step passes
  // through here, from a KKT solve or a QP solve. Fills everything in `step`
  // except for shift, at_radius and gains. z_lower and z_upper are zero unless
  // a handler sets them, so a QP step fills them in afterwards. `products`, if
  // given, are those of dx with the same matrices.
  void CompleteStep(const Iterate& iterate, const Values& values,
                    const Derivatives& derivatives, const HessianView& hessian,
                    Step* step, const KktProducts* products = nullptr) const;

  void StepAccepted(const Values& values, Iterate* iterate);

  // The gradient of the original Lagrangian, as Update takes it.
  void LagrangianGradient(const Iterate& iterate,
                          const Derivatives& derivatives,
                          VectorRef gradient) const;

  // Lets each handler move on to its next inner problem. If this returns true,
  // slacks and measures are out of date, and acceptance must be reset.
  bool Update(const ConstVectorRef& gradient, const Values& values,
              Iterate* iterate);

  void SaveParameters(Trajectory* trajectory) const;

 private:
  const ProblemInfo* info_;
  std::vector<RowTreatment> treatments_;
  std::vector<std::unique_ptr<ConstraintHandler>> handlers_;
  std::vector<unsigned char> pinned_;  // Empty if nothing is fixed.
  mutable Eigen::VectorXd work_;       // Size num_steps.
};

}  // namespace talweg
