// Evaluates one stage, for every class that needs a control problem's functions
// or derivatives. Internal.

#pragma once

#include <optional>
#include <utility>
#include <vector>

#include "slop/core/matrix_ref.h"
#include "slop/core/types.h"
#include "slop/problem/evaluator.h"
#include "slop/problem/finite_difference.h"
#include "slop/problem/stage.h"

namespace slop {

// Which functions of a stage to evaluate.
struct StageParts {
  bool cost = false;
  bool residuals = false;
  bool dynamics = false;
  bool constraints = false;

  bool any() const { return cost || residuals || dynamics || constraints; }
  StageParts operator&(const StageParts& o) const {
    return {cost && o.cost, residuals && o.residuals, dynamics && o.dynamics,
            constraints && o.constraints};
  }
};

// Owns all the memory it works in, so different stages can be evaluated on
// different threads. Nothing allocates after construction.
//
// Rows, columns and values are not scaled. Columns are steps of [x, u, p].
class StageEvaluator {
 public:
  struct Options {
    FiniteDifferenceScheme differences = FiniteDifferenceScheme::kCentral;
    // Ignore the stage's own first or second derivatives.
    bool replace_first = false;
    bool replace_second = false;
  };

  // `stage` is not owned and must be valid.
  StageEvaluator(Stage* stage, Index index, const Options& options);
  StageEvaluator(StageEvaluator&&) = default;

  // Reads the stage's bounds again, for probing, and forgets the point.
  void Restart(const Bounds& parameters);

  // Typical sizes of steps, for probing. All 1 unless this is called.
  void SetStepSizes(const ConstVectorRef& xu,
                    const ConstVectorRef& parameters) {
    space_.scale << xu, parameters;
  }

  void ForgetPoint() {
    has_point_ = false;
    has_prediction_ = false;
  }

  // Sets the current point, for everything below. `xu` holds the state and the
  // control. Calls NewPoint only if something changed.
  void MoveTo(const ConstVectorRef& xu, const ConstVectorRef& parameters) {
    eigen_assert(xu.size() == num_x_ + num_u_ && parameters.size() == num_p_);
    MoveTo(xu.data(), parameters.data());
  }
  void MoveTo(const double* xu, const double* parameters);
  void StepAccepted(const ConstVectorRef& xu, const ConstVectorRef& parameters);

  // ---- Values ----

  double Cost() { return stage_->Cost(At(), nullptr); }
  // Leaves out the weights and losses.
  void Residuals(VectorRef values) { stage_->Residuals(At(), values, nullptr); }
  void Constraints(VectorRef values) {
    stage_->Constraints(At(), values, nullptr);
  }
  // The predicted next state, which is kept until the point changes.
  const Eigen::VectorXd& NextState();
  // If false, NextState() has to call the stage.
  bool has_next_state() const { return has_prediction_; }
  // The dynamics rows, NextState() - next.
  void Gap(const ConstVectorRef& next, VectorRef gap) {
    GapFrom(next, NextState(), gap);
  }
  // The same for a given prediction.
  void GapFrom(const ConstVectorRef& next, const ConstVectorRef& predicted,
               VectorRef gap) const;
  // Sum of the losses.
  double TotalLoss(const ConstVectorRef& residuals) const;

  // ---- First derivatives ----

  // Evaluates the derivatives of `parts`. The matrices may be empty if their
  // part is not asked for. Otherwise they must start at zero and keep their
  // values between calls.
  //   gap          tangent size of the next state x n
  //   gap_next     the same, with respect to the next state. For a Euclidean
  //                one it is always minus the identity, and may be left empty.
  void Differentiate(const StageParts& parts, const ConstVectorRef& next,
                     MatrixRef residuals, MatrixRef gap, MatrixRef gap_next,
                     MatrixRef constraints);
  // From the last Differentiate.
  const Eigen::VectorXd& cost_gradient() const { return first_.gradient; }
  const Eigen::VectorXd& residuals() const { return first_.base.residuals; }
  // Values that came with it, for parts that were asked for.
  double cost() const { return first_.base.cost; }
  const Eigen::VectorXd& constraints() const { return first_.base.constraints; }
  const Eigen::VectorXd& next_state() const { return first_.base.next; }

  // Adds the residuals' part to `gradient`, and sets `diagonal` to that of the
  // Gauss-Newton matrix.
  void AddLossGradient(MatrixRef jacobian, VectorRef gradient,
                       VectorRef diagonal);

  // ---- Second derivatives, at the point of the last Differentiate ----

  // Makes the functions below use the current point instead. `next` is the next
  // state.
  void PrepareHessian(const ConstVectorRef& next);

  // Fills `hessian`, which it clears first, with what the stage supplies of
  //   cost_scale * Hessian(cost) + sum_i weights[i] * Hessian(row i).
  // Weights may be null for parts that are not wanted.
  void LagrangianHessian(double cost_scale, const double* gap_weights,
                         const double* constraint_weights, MatrixRef hessian);
  // Adds the residuals' part. With `exact`, groups that supply second
  // derivatives use them. The rest is Gauss-Newton. Returns whether it added
  // more than Gauss-Newton would.
  bool AddResidualCurvature(double scale, bool exact, MatrixRef jacobian,
                            MatrixRef hessian);
  // Adds what the stage supplies of sum_i weights[i] * Hessian(residual i).
  // Returns whether that is not zero.
  bool AddResidualHessian(const double* weights, MatrixRef hessian);

  bool supplies_hessian() const;
  bool supplies_residual_hessian() const {
    return calls_residual_hessian_ || probes_residual_hessian_;
  }
  // Which derivatives the stage writes at least a part of itself.
  const StageParts& analytic() const { return analytic_; }
  bool differences_cost() const { return probed_.cost; }
  bool differences_dynamics() const { return probed_.dynamics; }
  bool differences_residual(Index i) const { return residual_probed_[i] != 0; }
  bool differences_constraint(Index i) const {
    return constraint_probed_[i] != 0;
  }
  bool has_analytic_hessian() const {
    return calls_hessian_ || calls_residual_hessian_;
  }

  // Probes since the last call.
  int TakeProbes() { return std::exchange(num_probes_, 0); }

  Index num_steps() const { return space_.num_steps(); }
  const ProbeSpace& space() const { return space_; }

 private:
  // hessian += jacobian' * weighted_jacobian_, if that is mostly zeros.
  bool AddSparseGaussNewton(const MatrixRef::DenseMap& jacobian,
                            MatrixRef::DenseMap hessian);

  struct Sample {
    double cost = 0.0;
    Eigen::VectorXd residuals;
    Eigen::VectorXd next;
    Eigen::VectorXd constraints;
  };
  struct Workspace {
    Eigen::VectorXd gradient;
    Sample base;
    Sample forward;
    Sample backward;
    Eigen::VectorXd point;
    Eigen::VectorXd probe;
    ProbeSteps steps;
  };
  // Where second derivatives come from. Neither if there are none.
  struct Supply {
    bool analytic = false;
    bool probed = false;
    bool any() const { return analytic || probed; }
  };

  const StagePoint& At() const {
    eigen_assert(num_x_ == 0 || at_->x.data() == point_.data());
    return *at_;
  }
  Workspace MakeWorkspace() const;
  void MoveToPoint(const Eigen::VectorXd& z) {
    MoveTo(z.data(), z.data() + num_x_ + num_u_);
  }
  // The derivatives as the stage defines them: rows of `dynamics` are steps at
  // the predicted next state. Leaves the stage elsewhere if it had to probe.
  void Raw(const StageParts& parts, MatrixRef residuals, MatrixRef dynamics,
           MatrixRef constraints, Workspace& work);
  void Probe(const StageParts& parts, const Eigen::VectorXd& z, Sample& sample);
  // Of cost_scale * cost and the other parts with their weights.
  void AddProbedHessian(const StageParts& parts, double cost_scale,
                        MatrixRef hessian);
  void AddGaussNewton(double scale, bool exact, MatrixRef jacobian,
                      MatrixRef hessian);

  Stage* stage_;
  const StageStructure& structure_;
  Index index_;
  double central_step_;  // 0 for forward differences.
  Index num_x_;          // Point size.
  Index num_u_;
  Index num_p_;
  Index num_residuals_ = 0;
  Index num_constraints_ = 0;
  Index num_gap_ = 0;
  const Manifold* next_ = nullptr;  // Null if Euclidean, or without dynamics.

  // What the stage's own code is called for, and what is probed. Both can hold
  // for residuals and constraints, whose groups have their own sources.
  StageParts analytic_;
  StageParts probed_;
  std::vector<unsigned char> residual_probed_;    // By row.
  std::vector<unsigned char> constraint_probed_;  // By row.
  Supply cost_hessian_;
  Supply dynamics_hessian_;
  std::vector<Supply> constraint_hessian_;  // By row.
  std::vector<Supply> residual_hessian_;    // By row.
  bool calls_hessian_ = false;
  bool probes_hessian_ = false;
  bool calls_residual_hessian_ = false;
  bool probes_residual_hessian_ = false;

  Eigen::VectorXd point_;  // Where the stage object is: x, u and p.
  // Views of it, made once: each costs as much as evaluating a small function.
  std::optional<StagePoint> at_;
  bool has_point_ = false;
  Eigen::VectorXd prediction_;
  bool has_prediction_ = false;

  ProbeSpace space_;
  Eigen::VectorXd dx_;
  int num_probes_ = 0;
  Workspace first_;
  // Only used if the next state is curved.
  Eigen::MatrixXd raw_dynamics_;
  Eigen::MatrixXd gap_from_;
  Eigen::MatrixXd gap_to_;  // Derivative of the gap by the predicted state.
  Eigen::VectorXd tangent_;

  Eigen::MatrixXd weighted_jacobian_;
  Eigen::VectorXd product_;
  Eigen::Matrix<Index, Eigen::Dynamic, 1> row_nonzeros_;
  Eigen::VectorXi columns_of_row_;

  Eigen::VectorXd dynamics_weights_;
  Eigen::VectorXd constraint_weights_;
  std::optional<StageMultipliers> multipliers_;  // Views of these two.
  Eigen::VectorXd loss_weights_;  // d(loss) / d(residual i), times scale.
  // Those given to AddResidualHessian, but 0 for rows that the source in use
  // does not supply.
  Eigen::VectorXd residual_weights_;
  Eigen::MatrixXd residual_curvature_;  // Zero between calls.
  Eigen::VectorXd hessian_point_;
  // Only used to find second derivatives by differences.
  Workspace second_;
  Eigen::MatrixXd second_residuals_;
  Eigen::MatrixXd second_dynamics_;
  Eigen::MatrixXd second_constraints_;
  Eigen::VectorXd hessian_probe_;
  ProbeSteps hessian_steps_;
  Eigen::VectorXd base_product_;
  Eigen::MatrixXd columns_;
};

}  // namespace slop
