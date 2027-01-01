// Evaluates an OcpProblem in its own layout, stage by stage.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "slop/problem/evaluator.h"
#include "slop/problem/flat_ocp.h"
#include "slop/problem/stage_evaluator.h"

namespace slop {
namespace {

// Loops over the numbers of one stage. See stage_evaluator.cc.

void Scale(double factor, double* v, Index size) {
  for (Index i = 0; i < size; ++i) v[i] *= factor;
}

bool AllFinite(const double* v, Index size) {
  bool finite = true;
  for (Index i = 0; i < size; ++i) {
    finite &= std::abs(v[i]) <= std::numeric_limits<double>::max();
  }
  return finite;
}

// The blocks of a stage have no gaps between their columns.
bool AllFinite(const StoredMatrix::DenseMap& m) {
  return AllFinite(m.data(), m.size());
}

MatrixRef ToRef(const StoredMatrix::DenseMap& m) {
  return MatrixRef(const_cast<double*>(m.data()), m.rows(), m.cols(),
                   m.outerStride());
}

class OcpEvaluator final : public Evaluator {
 public:
  OcpEvaluator(OcpProblem problem, const EvaluatorOptions& options)
      : Evaluator(options),
        problem_(std::move(problem)),
        options_(options),
        ledger_(options.ledger) {}

  absl::Status Setup();

  std::string FindChange() const override;

  void StartSolve() override {
    counts_ = EvaluationCounts();
    rollout_counted_ = false;
    derivatives_.jacobian.values().setZero();
    residual_jacobian_.values().setZero();
    hessian_.values().setZero();
    FlattenBounds(problem_, &flat_);
    ReadBounds(flat_);
    for (Work& work : stages_) {
      work.stage.Restart(problem_.parameter_bounds());
      work.next_state_scaling = -1;
    }
  }

  void SetStepSizes(const ConstVectorRef& sizes) override {
    Evaluator::SetStepSizes(sizes);
    for (size_t k = 0; k < stages_.size(); ++k) {
      const StageOffsets& s = info_.ocp->stages[k];
      stages_[k].stage.SetStepSizes(sizes.segment(s.x, s.nx + s.nu),
                                    sizes.tail(info_.ocp->num_parameters));
    }
  }

  void Integrate(const ConstVectorRef& x, const ConstVectorRef& dx,
                 VectorRef result) const override {
    if (flat_.manifold == nullptr) {
      result = x + dx;
    } else {
      flat_.manifold->Integrate(x, dx, result);
    }
  }

  void Difference(const ConstVectorRef& from, const ConstVectorRef& to,
                  VectorRef dx) const override {
    if (flat_.manifold == nullptr) {
      dx = to - from;
    } else {
      flat_.manifold->Difference(from, to, dx);
    }
  }

  bool EvaluateValues(const ConstVectorRef& x, Values* values) override {
    const TimeLedger::Scope scope(ledger_, TimeCategory::kEvaluation);
    values->rows.resize(info_.num_rows);
    ForEachStage(&value_work_,
                 [&](Index k) { EvaluateStage(k, x, values->rows); });
    double objective = 0.0;
    bool reused = rollout_counted_;
    for (const Work& work : stages_) {
      objective += work.objective;
      reused = reused && work.reused_next_state;
    }
    ++counts_.objective;
    if (info_.ocp->num_residuals > 0) ++counts_.residuals;
    // A rollout to this point has been counted already.
    if (info_.num_rows > 0 && !reused) ++counts_.constraints;
    rollout_counted_ = false;
    values->objective = info_.objective_scale * objective;
    return std::isfinite(values->objective) && values->rows.allFinite();
  }

  bool EvaluateDerivatives(const ConstVectorRef& x) override {
    const TimeLedger::Scope scope(ledger_, TimeCategory::kEvaluation);
    ForEachStage(&derivative_work_, [&](Index k) { DifferentiateStage(k, x); });
    ++(analytic_.cost ? counts_.gradient : counts_.objective);
    if (info_.ocp->num_residuals > 0) {
      ++(analytic_.residuals ? counts_.residual_jacobian : counts_.residuals);
    }
    if (info_.num_rows > 0) {
      ++(analytic_.dynamics || analytic_.constraints ? counts_.jacobian
                                                     : counts_.constraints);
    }
    CountProbes();
    // Every stage has written its own part. The parameters' is a sum.
    const Index p = info_.num_steps - info_.ocp->parameters;
    derivatives_.gradient.tail(p).setZero();
    derivatives_.gauss_newton_diagonal.tail(p).setZero();
    bool finite = true;
    for (const Work& work : stages_) {
      finite = finite && work.finite;
      if (p == 0) continue;
      derivatives_.gradient.tail(p) += work.gradient.tail(p);
      derivatives_.gauss_newton_diagonal.tail(p) += work.diagonal.tail(p);
    }
    return finite;
  }

  bool EvaluateHessian(const HessianParts& parts,
                       const ConstVectorRef& weights) override {
    const TimeLedger::Scope scope(ledger_, TimeCategory::kEvaluation);
    ForEachStage(&hessian_work_,
                 [&](Index k) { FillHessian(k, parts, weights); });
    if (has_analytic_hessian_) ++counts_.hessian;
    CountProbes();
    has_residual_curvature_ =
        std::any_of(stages_.begin(), stages_.end(),
                    [](const Work& work) { return work.residual_curvature; });
    return std::all_of(stages_.begin(), stages_.end(),
                       [](const Work& work) { return work.finite; });
  }

  bool PredictNextState(Index k, const ConstVectorRef& x,
                        VectorRef next_state) override {
    const TimeLedger::Scope scope(ledger_, TimeCategory::kEvaluation);
    eigen_assert(k + 1 < problem_.num_stages());
    StageEvaluator& stage = stages_[k].stage;
    MoveStage(k, x);
    if (k == 0) rollout_counted_ = false;
    if (!stage.has_next_state() && !rollout_counted_) {
      ++counts_.constraints;
      rollout_counted_ = true;
    }
    next_state = stage.NextState();
    return next_state.allFinite();
  }

  bool TakeProblem(Evaluator* other) override {
    auto* source = dynamic_cast<OcpEvaluator*>(other);
    if (source == nullptr || !HaveSameStructure(info_, source->info_)) {
      return false;
    }
    problem_ = std::move(source->problem_);
    flat_ = std::move(source->flat_);
    stages_ = std::move(source->stages_);
    analytic_ = source->analytic_;
    has_analytic_hessian_ = source->has_analytic_hessian_;
    return true;
  }

  void StepAccepted(const ConstVectorRef& x) override {
    const TimeLedger::Scope scope(ledger_, TimeCategory::kEvaluation);
    for (Index k = 0; k < problem_.num_stages(); ++k) {
      stages_[k].stage.StepAccepted(StageVariables(k, x), Parameters(x));
    }
  }

  void MoveTo(const ConstVectorRef& x) override {
    for (Index k = 0; k < problem_.num_stages(); ++k) MoveStage(k, x);
  }

  OcpProblem* ocp_problem() override { return &problem_; }

 protected:
  ResidualsView ViewResiduals() const override {
    ResidualsView view{.groups = &flat_.residuals,
                       .values = Eigen::VectorXd(info_.ocp->num_residuals),
                       .jacobian = &residual_jacobian_};
    for (size_t k = 0; k < stages_.size(); ++k) {
      const StageOffsets& s = info_.ocp->stages[k];
      view.values.segment(s.residuals, s.num_residuals) = stages_[k].residuals;
      if (view.stage < 0 && !std::isfinite(stages_[k].objective)) {
        view.stage = static_cast<Index>(k);
      }
    }
    return view;
  }
  bool UsesDifferences(Part part, Index index) const override {
    for (size_t k = 0; k < stages_.size(); ++k) {
      const StageOffsets& s = info_.ocp->stages[k];
      const StageEvaluator& stage = stages_[k].stage;
      const auto within = [index](Index first, Index size) {
        return index >= first && index < first + size;
      };
      if (part == Part::kResidual && within(s.residuals, s.num_residuals)) {
        return stage.differences_residual(index - s.residuals);
      }
      if (part == Part::kRow && within(s.dynamics, s.num_dynamics)) {
        return stage.differences_dynamics();
      }
      if (part == Part::kRow && within(s.constraints, s.num_constraints)) {
        return stage.differences_constraint(index - s.constraints);
      }
      if (part == Part::kObjective && within(s.x, s.nx + s.nu)) {
        return stage.differences_cost();
      }
    }
    return false;  // An initial row, or a parameter, which any stage can use.
  }

 private:
  // A stage's evaluator, and what it found.
  struct Work {
    Work(Stage* stage, Index k, const EvaluatorOptions& options)
        : stage(stage, k, {.differences = options.differences}),
          gradient(Eigen::VectorXd::Zero(this->stage.num_steps())),
          diagonal(gradient) {}

    StageEvaluator stage;
    bool has_curved_next = false;
    double objective = 0.0;
    bool reused_next_state = false;
    bool finite = false;
    bool residual_curvature = false;
    // The scaling with which the derivative by the next state was written, for
    // Euclidean ones, where it does not depend on the point. -1 for none.
    int next_state_scaling = -1;
    Eigen::VectorXd residuals;  // At trial points.
    // By step of [x, u, p].
    Eigen::VectorXd gradient;
    Eigen::VectorXd diagonal;
  };

  // Calls f(k) for every stage, on several threads if there is a pool. f may
  // only write memory that belongs to stage k. Sums over stages come later, in
  // order.
  template <typename F>
  void ForEachStage(LoopWork* work, const F& f) {
    if (options_.pool != nullptr) {
      options_.pool->For(problem_.num_stages(), work, f);
    } else {
      for (Index k = 0; k < problem_.num_stages(); ++k) f(k);
    }
  }

  ConstVectorRef StageVariables(Index k, const ConstVectorRef& x) const {
    const StagePoints& points = info_.stage_points[k];
    return x.segment(points.x, points.nx + points.nu);
  }
  ConstVectorRef State(Index k, const ConstVectorRef& x) const {
    if (k >= problem_.num_stages()) return x.head(0);
    return x.segment(info_.stage_points[k].x, info_.stage_points[k].nx);
  }
  ConstVectorRef Parameters(const ConstVectorRef& x) const {
    return x.tail(info_.ocp->num_parameters);
  }
  void MoveStage(Index k, const ConstVectorRef& x) {
    eigen_assert(x.size() == info_.num_points);
    stages_[k].stage.MoveTo(x.data() + info_.stage_points[k].x,
                            x.data() + x.size() - info_.ocp->num_parameters);
  }

  void EvaluateStage(Index k, const ConstVectorRef& x, VectorRef rows);
  void DifferentiateStage(Index k, const ConstVectorRef& x);
  void FillHessian(Index k, const HessianParts& parts,
                   const ConstVectorRef& weights);

  void CountProbes() {
    int most = 0;
    for (Work& work : stages_) most = std::max(most, work.stage.TakeProbes());
    counts_.finite_difference_probes += most;
  }

  OcpProblem problem_;
  EvaluatorOptions options_;
  TimeLedger* ledger_;
  LoopWork value_work_;
  LoopWork derivative_work_;
  LoopWork hessian_work_;
  NlpStructure flat_;
  std::vector<Work> stages_;
  StageParts analytic_;  // Of any stage.
  bool has_analytic_hessian_ = false;
  bool rollout_counted_ = false;
  StoredMatrix residual_jacobian_;
  Eigen::VectorXd weights_;  // For the original rows.

  // The step from the given initial state to the first state. Used by stage 0.
  Eigen::VectorXd initial_step_;
  Eigen::MatrixXd initial_from_;
  Eigen::MatrixXd initial_to_;
};

std::string OcpEvaluator::FindChange() const {
  const auto fits = [](const Eigen::VectorXd& bound, Index size) {
    return bound.size() == 0 || bound.size() == size;
  };
  size_t num_groups = 1;  // Of the initial rows.
  for (Index k = 0; k < problem_.num_stages(); ++k) {
    const StageStructure& now = problem_.stage(k).structure();
    const StagePoints& points = info_.stage_points[k];
    const StageOffsets& before = info_.ocp->stages[k];
    bool same = now.num_controls == before.nu &&
                now.num_parameters == info_.ocp->num_parameters &&
                fits(now.x_lower, points.nx) && fits(now.x_upper, points.nx) &&
                fits(now.u_lower, points.nu) && fits(now.u_upper, points.nu);
    num_groups += (now.next_state != nullptr) + now.constraints.size();
    Index num_constraints = 0;
    for (const ConstraintGroup& group : now.constraints) {
      num_constraints += group.lower.size();
      same &= group.lower.size() == group.upper.size();
    }
    Index num_residuals = 0;
    for (const ResidualGroup& group : now.residuals) {
      num_residuals += group.size;
    }
    if (!same || num_constraints != before.num_constraints ||
        num_residuals != before.num_residuals) {
      return absl::StrCat(
          "stage ", k,
          ": the number of variables, rows or bounds has changed, which only "
          "ShiftHorizon allows");
    }
  }
  if (num_groups != flat_.constraints.size()) {
    return "the number of constraint groups has changed";
  }
  return "";
}

absl::Status OcpEvaluator::Setup() {
  if (absl::Status status = problem_.Validate(); !status.ok()) return status;
  flat_ = FlattenStructure(problem_);
  if (absl::Status status = SetUpInfo(flat_); !status.ok()) return status;
  for (const Index j : problem_.initial_fixed()) info_.initial[j] = 1;
  Index point = 0;
  stages_.reserve(problem_.num_stages());
  for (Index k = 0; k < problem_.num_stages(); ++k) {
    const StageStructure& s = problem_.stage(k).structure();
    const Index nx = s.state->point_size();
    info_.stage_points.push_back(
        {.x = point, .nx = nx, .u = point + nx, .nu = s.num_controls});
    point += nx + s.num_controls;
    Work& work = stages_.emplace_back(&problem_.stage(k), k, options_);
    work.has_curved_next =
        s.next_state != nullptr && !s.next_state->is_euclidean();
    work.residuals = Eigen::VectorXd::Zero(info_.ocp->stages[k].num_residuals);
    work.stage.Restart(problem_.parameter_bounds());
    const StageParts& analytic = work.stage.analytic();
    analytic_.cost |= analytic.cost;
    analytic_.residuals |= analytic.residuals;
    analytic_.dynamics |= analytic.dynamics;
    analytic_.constraints |= analytic.constraints;
    has_analytic_hessian_ |= work.stage.has_analytic_hessian();
  }
  derivatives_.gradient = Eigen::VectorXd::Zero(info_.num_steps);
  derivatives_.gauss_newton_diagonal = derivatives_.gradient;
  derivatives_.jacobian = StoredMatrix::OcpJacobian(info_.ocp);
  residual_jacobian_ = StoredMatrix::OcpResidualJacobian(info_.ocp);
  hessian_ = StoredMatrix::OcpHessian(info_.ocp);
  weights_ = Eigen::VectorXd::Zero(info_.num_rows);
  const Index nx = info_.ocp->stages[0].nx;
  initial_step_ = Eigen::VectorXd::Zero(nx);
  initial_from_ = Eigen::MatrixXd::Zero(nx, nx);
  initial_to_ = initial_from_;
  UpdateBoundKinds();
  return absl::OkStatus();
}

void OcpEvaluator::EvaluateStage(Index k, const ConstVectorRef& x,
                                 VectorRef rows) {
  const StageOffsets& s = info_.ocp->stages[k];
  Work& work = stages_[k];
  MoveStage(k, x);
  work.objective = work.stage.Cost();
  if (s.num_residuals > 0) {
    work.stage.Residuals(work.residuals);
    work.objective += work.stage.TotalLoss(work.residuals);
  }
  work.reused_next_state = s.num_dynamics == 0 || work.stage.has_next_state();
  if (s.num_dynamics > 0 && !work.has_curved_next) {
    const double* next = x.data() + info_.stage_points[k + 1].x;
    const Eigen::VectorXd& predicted = work.stage.NextState();
    for (Index i = 0; i < s.num_dynamics; ++i) {
      rows[s.dynamics + i] = predicted[i] - next[i];
    }
  } else if (s.num_dynamics > 0) {
    work.stage.Gap(State(k + 1, x), rows.segment(s.dynamics, s.num_dynamics));
  }
  if (s.num_constraints > 0) {
    work.stage.Constraints(rows.segment(s.constraints, s.num_constraints));
  }
  if (scales_rows_) {
    const Index size = s.num_dynamics + s.num_constraints;
    rows.segment(s.dynamics, size).array() *=
        info_.row_scale.segment(s.dynamics, size).array();
  }
  if (k > 0 || info_.ocp->num_initial_rows == 0) return;
  problem_.stage(0).structure().state->Difference(problem_.initial_state(),
                                                  State(0, x), initial_step_);
  for (Index i = 0; i < info_.ocp->num_initial_rows; ++i) {
    rows[i] = info_.row_scale[i] * initial_step_[problem_.initial_fixed()[i]];
  }
}

void OcpEvaluator::DifferentiateStage(Index k, const ConstVectorRef& x) {
  const StageOffsets& s = info_.ocp->stages[k];
  Work& work = stages_[k];
  MoveStage(k, x);
  auto rows = derivatives_.jacobian.stage(k);
  auto residuals = residual_jacobian_.stage(k);
  const MatrixRef all_rows = ToRef(rows);
  const bool writes_next =
      s.num_dynamics > 0 &&
      (work.has_curved_next || work.next_state_scaling != num_scalings_);
  // Writing access makes the matrix forget that this block is diagonal.
  const MatrixRef next = writes_next
                             ? ToRef(derivatives_.jacobian.next_state(k))
                             : MatrixRef(nullptr, 0, 0, 0);
  work.stage.Differentiate(
      {.cost = true,
       .residuals = s.num_residuals > 0,
       .dynamics = s.num_dynamics > 0,
       .constraints = s.num_constraints > 0},
      State(k + 1, x), ToRef(residuals),
      all_rows.Block(0, 0, s.num_dynamics, rows.cols()), next,
      all_rows.Block(s.num_dynamics, 0, s.num_constraints, rows.cols()));
  const Index n = rows.cols();
  const double* cost_gradient = work.stage.cost_gradient().data();
  double* gradient = work.gradient.data();
  double* diagonal = work.diagonal.data();
  for (Index i = 0; i < n; ++i) gradient[i] = cost_gradient[i];
  if (s.num_residuals > 0) {
    work.stage.AddLossGradient(ToRef(residuals), work.gradient, work.diagonal);
  }
  if (info_.objective_scale != 1.0) {
    Scale(info_.objective_scale, gradient, n);
    Scale(info_.objective_scale, diagonal, n);
  }
  for (Index i = 0; i < s.nx + s.nu; ++i) {
    derivatives_.gradient[s.x + i] = gradient[i];
    derivatives_.gauss_newton_diagonal[s.x + i] = diagonal[i];
  }
  if (scales_rows_) {
    rows.array().colwise() *=
        info_.row_scale.segment(s.dynamics, rows.rows()).array();
    if (writes_next) {
      next.dense().array().colwise() *=
          info_.row_scale.segment(s.dynamics, s.num_dynamics).array();
    }
  }
  work.finite = AllFinite(gradient, n) && AllFinite(rows) &&
                AllFinite(residuals) &&
                AllFinite(work.stage.residuals().data(), s.num_residuals) &&
                (!writes_next || next.dense().allFinite());
  work.next_state_scaling = num_scalings_;
  if (writes_next && !work.has_curved_next) {
    derivatives_.jacobian.SetNextIsDiagonal(k);
  }
  if (k > 0 || info_.ocp->num_initial_rows == 0) return;
  problem_.stage(0).structure().state->DifferenceJacobians(
      problem_.initial_state(), State(0, x), initial_from_, initial_to_);
  auto initial = derivatives_.jacobian.initial();
  for (Index i = 0; i < info_.ocp->num_initial_rows; ++i) {
    initial.row(i) =
        info_.row_scale[i] * initial_to_.row(problem_.initial_fixed()[i]);
  }
  work.finite = work.finite && initial.allFinite();
}

void OcpEvaluator::FillHessian(Index k, const HessianParts& parts,
                               const ConstVectorRef& weights) {
  const StageOffsets& s = info_.ocp->stages[k];
  Work& work = stages_[k];
  const double objective = parts.objective * info_.objective_scale;
  const Index size = s.num_dynamics + s.num_constraints;
  for (Index i = s.dynamics; i < s.dynamics + size; ++i) {
    weights_[i] = weights[i] * info_.row_scale[i];
  }
  auto hessian = hessian_.stage(k);
  const MatrixRef ref = ToRef(hessian);
  work.stage.LagrangianHessian(
      objective, parts.dynamics ? weights_.data() + s.dynamics : nullptr,
      parts.constraints ? weights_.data() + s.constraints : nullptr, ref);
  work.residual_curvature =
      s.num_residuals > 0 && objective != 0.0 &&
      work.stage.AddResidualCurvature(objective, parts.residuals,
                                      ToRef(residual_jacobian_.stage(k)), ref);
  work.finite = AllFinite(hessian);
}

}  // namespace

absl::StatusOr<std::unique_ptr<Evaluator>> MakeEvaluator(
    OcpProblem problem, const EvaluatorOptions& options) {
  return MakeEvaluator(&problem, options);
}

absl::StatusOr<std::unique_ptr<Evaluator>> MakeEvaluator(
    OcpProblem* problem, const EvaluatorOptions& options) {
  auto evaluator = std::make_unique<OcpEvaluator>(std::move(*problem), options);
  if (absl::Status status = evaluator->Setup(); !status.ok()) {
    *problem = std::move(*evaluator->ocp_problem());
    return status;
  }
  return evaluator;
}

}  // namespace slop
