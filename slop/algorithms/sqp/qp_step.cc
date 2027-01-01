// Steps from a QP: the model of the Lagrangian on the linearized constraints.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <variant>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "slop/algorithms/sqp/sqp.h"
#include "slop/linalg/solvers.h"
#include "slop/qp/active_set.h"
#include "slop/qp/backends.h"
#include "slop/qp/nonconvex_qp.h"
#include "slop/qp/shifted_qp.h"
#include "slop/riccati/riccati.h"

namespace slop {
namespace {

constexpr double kQpTolerance = 1e-9;
// For kInterior without stages. It leaves less clear than PIQP which bounds are
// active. With 1e-9, the active-set method that follows takes many more steps
// on `large_zigzag`.
constexpr double kInteriorTolerance = 1e-12;
// Steps of the active-set method that follow a shifted QP. Each is a
// factorization.
constexpr int kMaxPolishSteps = 50;
// With stages, a QP costs little more than 10 of these steps, and more than 3
// cost more time than they save. Without any, `quadpendulum_margin` and
// `mpc_go2` fail, whose Hessians need a shift.
constexpr int kMaxPolishStepsWithStages = 3;

// Restoration of a control problem keeps curvature below this radius: at a
// minimum of the violations, a linear model only zigzags. Without this,
// `arm6_t05` takes hundreds of iterations.
constexpr double kLeastLinearRadius = 0.01;

class QpStepSolver final : public StepSolver {
 public:
  // With `polish`, follows the QP with an active-set method that uses the
  // original Hessian and state.kkt_solver. That is only for backends that
  // change the Hessian of the QP. `falls_back` asks the Hessian model for a
  // simpler Hessian before shifting one.
  QpStepSolver(std::unique_ptr<QpBackend> backend, bool polish,
               const Evaluator& evaluator, bool falls_back = false,
               double tolerance = kQpTolerance)
      : backend_(std::move(backend)),
        polish_(polish),
        falls_back_(falls_back),
        tolerance_(tolerance) {
    const ProblemInfo& info = evaluator.info();
    qp_.a = &evaluator.derivatives().jacobian;
    qp_.diagonal.setZero(info.num_steps);
    qp_.gradient.setZero(info.num_steps);
    qp_.lower.setZero(info.num_steps);
    qp_.upper.setZero(info.num_steps);
    qp_.row_lower.setZero(info.num_rows);
    qp_.row_upper.setZero(info.num_rows);
    room_below_.setZero(info.num_steps);
    room_above_.setZero(info.num_steps);
  }

  void Reset() override {
    has_result_ = false;
    backend_->Reset();
    kkt_step_.Reset();
  }

  StepStatus Prepare(SolverState& state) override {
    if (!state.hessian_model->Evaluate(state, &view_)) {
      return StepStatus::kFailed;
    }
    const ProblemInfo& info = state.evaluator->info();
    const Point& at = state.current;
    // QP solvers know one kind of Hessian, or none.
    qp_.hessian = view_.identity > 0.0 ? ExpandLBfgs() : view_.matrix;
    qp_.step_size = info.step_size;
    qp_.gradient = state.formulation->objective_weight() *
                   state.evaluator->derivatives().gradient;
    SetRows(state, at.values.rows);
    for (Index j = 0; j < info.num_steps; ++j) {
      const Index p = info.point_of_step[j];
      // Rounding can leave x beyond its bound by an ulp.
      const double x = p < 0 ? 0.0 : at.iterate.x[p];
      room_below_[j] = std::min(0.0, info.lower[j] - x);
      room_above_[j] = std::max(0.0, info.upper[j] - x);
      if (info.fixed[j]) room_below_[j] = room_above_[j] = 0.0;
    }
    active_set_is_current_ = false;
    backend_is_current_ = false;
    return StepStatus::kOk;
  }

  StepStatus Compute(const StepRequest& request, SolverState& state,
                     Step* step) override {
    radius_ = request.radius * state.evaluator->info().step_size;
    qp_.lower = room_below_.cwiseMax(-radius_);
    qp_.upper = room_above_.cwiseMin(radius_);
    const StepStatus status = Solve(state);
    if (status == StepStatus::kOk) Complete(state, state.current.values, step);
    return status;
  }

  StepStatus Correct(const ConstVectorRef& rows, SolverState& state,
                     Step* step) override {
    const auto& treatments = state.formulation->treatments();
    corrected_.objective = state.current.values.objective;
    corrected_.rows = state.current.values.rows;
    for (Index i = 0; i < rows.size(); ++i) {
      if (treatments[i].method == RowMethod::kExact ||
          treatments[i].method == RowMethod::kPenalized) {
        corrected_.rows[i] = rows[i];
      }
    }
    SetRows(state, corrected_.rows);
    const StepStatus status = Solve(state);
    if (status == StepStatus::kOk) Complete(state, corrected_, step);
    SetRows(state, state.current.values.rows);
    return status;
  }

 private:
  const StoredMatrix* ExpandLBfgs() {
    const Index n = qp_.diagonal.size();
    if (full_hessian_.rows() != n) {
      full_hessian_ = StoredMatrix::Dense(n, n, /*symmetric=*/true);
    }
    auto full = full_hessian_.dense();
    full.setZero();
    full.diagonal().setConstant(view_.identity);
    if (view_.low_rank != nullptr) {
      const LowRankUpdate& update = *view_.low_rank;
      full += update.u * update.sigma.asDiagonal() * update.u.transpose();
    }
    return &full_hessian_;
  }

  void SetRows(const SolverState& state, const Eigen::VectorXd& c) {
    const ProblemInfo& info = state.evaluator->info();
    const auto& treatments = state.formulation->treatments();
    bool any_soft = false;
    for (Index i = 0; i < info.num_rows; ++i) {
      const bool is_free = treatments[i].method == RowMethod::kFree;
      qp_.row_lower[i] = is_free ? -kInfinity : info.row_lower[i] - c[i];
      qp_.row_upper[i] = is_free ? kInfinity : info.row_upper[i] - c[i];
      any_soft |= treatments[i].method == RowMethod::kPenalized;
    }
    if (!any_soft) return;
    qp_.row_weight.setConstant(info.num_rows, kInfinity);
    for (Index i = 0; i < info.num_rows; ++i) {
      if (treatments[i].method == RowMethod::kPenalized) {
        qp_.row_weight[i] = treatments[i].weight;
      }
    }
  }

  // Whether restoration has relaxed the dynamics of a control problem too.
  static bool HasSoftDynamics(const SolverState& state) {
    const auto& first = state.evaluator->info().ocp->stages.front();
    return first.num_dynamics > 0 &&
           state.formulation->treatments()[first.dynamics].method ==
               RowMethod::kPenalized;
  }

  StepStatus Solve(SolverState& state) {
    const TimeLedger::Scope scope(state.ledger, TimeCategory::kLinearAlgebra);
    if (!is_set_up_) {
      backend_->set_kkt_solver(state.kkt_solver);
      if (const absl::Status status = backend_->Setup(qp_); !status.ok()) {
        state.failure =
            absl::StrCat("the QP solver could not start: ", status.message());
        return StepStatus::kFailed;
      }
      state.failure.clear();
      if (polish_ && state.kkt_solver != nullptr) {
        kkt_step_.set_solver(state.kkt_solver);
        active_set_ = std::make_unique<ActiveSet>(qp_.a->cols(), qp_.a->rows(),
                                                  &kkt_step_);
      }
      is_set_up_ = true;
    }
    qp_.deadline = state.deadline;
    if (qp_.is_late()) return StepStatus::kFailed;
    if (state.observers->wants(Interest::kSubproblems)) {
      state.observers->OnSubproblem(
          {.iteration = state.stats->iterations, .qp = &qp_});
    }
    // In restoration, violated rows have large multipliers. The shift that
    // their second derivatives need would make steps tiny. Control problems
    // keep them while their dynamics are hard.
    const bool simplify =
        state.formulation->objective_weight() == 0.0
            ? !qp_.a->is_ocp() ||
                  (HasSoftDynamics(state) && state.radius >= kLeastLinearRadius)
            : falls_back_;
    if (simplify && !backend_is_current_ && backend_->NeedsShift(qp_)) {
      state.hessian_model->Simplify(state, /*shifted=*/false);
    }
    QpResult found;
    if (TryLastActiveSet(&found)) {
      ++state.stats->qp_iterations;
      result_ = std::move(found);
      return StepStatus::kOk;
    }
    qp_.same_matrices = backend_is_current_;
    backend_->Solve(qp_, tolerance_, has_result_ ? &result_ : nullptr, &found);
    backend_is_current_ = true;
    state.stats->qp_iterations += found.iterations;
    switch (found.status) {
      case QpStatus::kSolved:
        state.stats->qp_iterations += Polish(&found);
        result_ = std::move(found);
        has_result_ = true;
        return StepStatus::kOk;
      case QpStatus::kInfeasible:
        return StepStatus::kInfeasible;
      default:
        return StepStatus::kFailed;
    }
  }

  void LoadActiveSet() {
    qp_.same_matrices = active_set_is_current_;
    active_set_->Load(qp_, kQpTolerance);
    active_set_is_current_ = true;
  }

  // Near the end of a solve, the active constraints stay the same.
  bool TryLastActiveSet(QpResult* found) {
    if (active_set_ == nullptr || !has_result_) return false;
    LoadActiveSet();
    active_set_->Guess(result_, /*prune=*/false);
    if (!active_set_->TryDirectly(found)) return false;
    // It must not lead uphill from a feasible point.
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(found->d.size());
    return CheckQp(qp_, *found).primal <= kUsableQpError &&
           (QpObjective(qp_, found->d) < QpObjective(qp_, zero) ||
            (qp_.row_lower.array() > 0.0).any() ||
            (qp_.row_upper.array() < 0.0).any());
  }

  // Goes on with the exact Hessian, from the solution of the shifted QP. If
  // that does not lead to a solution, takes the best point on the way. Returns
  // the number of steps.
  int Polish(QpResult* found) {
    if (active_set_ == nullptr) return 0;
    LoadActiveSet();
    active_set_->Guess(*found, /*prune=*/false);
    QpResult exact = *found;
    int steps = 0;
    const QpStatus status = active_set_->Run(
        qp_.a->is_ocp() ? kMaxPolishStepsWithStages : kMaxPolishSteps, &exact,
        &steps);
    if (status == QpStatus::kSolved &&
        CheckQp(qp_, exact).primal <= kUsableQpError) {
      *found = std::move(exact);
      return steps;
    }
    exact.d = active_set_->point();
    if (CheckQp(qp_, exact).primal <= kUsableQpError &&
        QpObjective(qp_, exact.d) < QpObjective(qp_, found->d)) {
      found->d = std::move(exact.d);
    }
    return steps;
  }

  void Complete(const SolverState& state, const Values& values, Step* step) {
    const ProblemInfo& info = state.evaluator->info();
    const Iterate& it = state.current.iterate;
    step->dx = result_.d;
    for (Index j = 0; j < info.num_steps; ++j) {
      const Index p = info.point_of_step[j];
      if (p < 0) continue;
      // Not even an ulp beyond the bounds: a logarithm may start there.
      double& d = step->dx[j];
      const double x = it.x[p];
      const double ulp =
          std::numeric_limits<double>::epsilon() * std::abs(x + d);
      if (d > 0.0 && x + d > info.upper[j]) d = std::max(0.0, d - ulp);
      if (d < 0.0 && x + d < info.lower[j]) d = std::min(0.0, d + ulp);
    }
    step->lambda = result_.y - it.lambda;
    state.formulation->CompleteStep(it, values, state.evaluator->derivatives(),
                                    view_, step);
    step->at_radius = false;
    // Interior solutions stay away from the radius by more than rounding. There
    // its multiplier tells: below the tolerance, a longer step gains nothing.
    const double least = state.config->tolerances.dual * info.objective_scale;
    for (Index j = 0; j < info.num_steps; ++j) {
      double z = info.fixed[j] ? 0.0 : result_.z[j];
      // The trust region is no constraint of the problem.
      if ((z > 0.0 && room_above_[j] > radius_[j]) ||
          (z < 0.0 && -room_below_[j] > radius_[j])) {
        step->at_radius |= std::abs(z) > least;
        z = 0.0;
      }
      if (std::abs(step->dx[j]) >= (1.0 - 1e-8) * radius_[j]) {
        step->at_radius = true;
      }
      step->z_upper[j] = std::max(0.0, z) - it.z_upper[j];
      step->z_lower[j] = std::max(0.0, -z) - it.z_lower[j];
    }
    step->shift = backend_->shift();
    state.stats->max_regularization =
        std::max(state.stats->max_regularization, step->shift);
    step->kkt_solver = nullptr;
  }

  std::unique_ptr<QpBackend> backend_;
  bool polish_;
  bool falls_back_;
  double tolerance_;
  KktEqualityStep kkt_step_;
  std::unique_ptr<ActiveSet> active_set_;  // Only to polish.
  bool is_set_up_ = false;
  // Whether each has seen the matrices of this point.
  bool backend_is_current_ = false;
  bool active_set_is_current_ = false;
  HessianView view_;
  StoredMatrix full_hessian_;  // Of L-BFGS.
  QpProblem qp_;
  QpResult result_;  // Of the last QP that had a solution.
  bool has_result_ = false;
  Eigen::VectorXd room_below_;  // From x to its bounds. Not positive.
  Eigen::VectorXd room_above_;  // Not negative.
  Eigen::VectorXd radius_;      // Per step coordinate.
  Values corrected_;
};

}  // namespace

bool UsesDenseQp(const MatrixLayout& layout, Index num_steps) {
  return num_steps <= (std::holds_alternative<DenseLayout>(layout) ? 300 : 100);
}

bool QpNeedsKktSolver(const SolverConfig& config, const MatrixLayout& layout) {
  const auto* qp = std::get_if<QpSolver>(&config.subproblem);
  const auto* lp = std::get_if<LpSolver>(&config.subproblem);
  return (qp != nullptr && qp->equality_step) ||
         (lp != nullptr && lp->equality_step) ||
         !std::holds_alternative<NoConvexification>(config.convexification) ||
         (qp != nullptr && qp->backend == QpBackendType::kInterior &&
          std::holds_alternative<OcpLayout>(layout));
}

absl::StatusOr<std::unique_ptr<StepSolver>> MakeQpStepSolver(
    const SolverConfig& config, const Evaluator& evaluator) {
  const ProblemInfo& info = evaluator.info();
  for (Index i = 0; i < info.num_rows; ++i) {
    if (info.soft(i).has_value() &&
        std::holds_alternative<L2Penalty>(*info.soft(i))) {
      return absl::UnimplementedError(
          "QP and LP solvers do not support soft constraints with an "
          "L2Penalty. Use an L1Penalty, or a residual");
    }
  }
  const bool needs_descent =
      !std::holds_alternative<TrustRegion>(config.mechanism);
  if (const auto* lp = std::get_if<LpSolver>(&config.subproblem)) {
    absl::StatusOr<std::unique_ptr<QpBackend>> backend = MakeLpBackend();
    if (!backend.ok()) return backend.status();
    if (lp->equality_step) {
      backend = std::make_unique<NonconvexQp>(
          *std::move(backend), nullptr,
          NonconvexQpOptions{.starts_with_lp = true});
    }
    return std::make_unique<QpStepSolver>(*std::move(backend),
                                          /*polish=*/false, evaluator);
  }
  const auto& options = std::get<QpSolver>(config.subproblem);
  const bool is_interior = options.backend == QpBackendType::kInterior;
  const bool has_stages = std::holds_alternative<OcpLayout>(info.layout);
  const bool is_small = UsesDenseQp(info.layout, info.num_steps);
  absl::StatusOr<std::unique_ptr<QpBackend>> convex;
  if (is_interior) {
    convex = has_stages ? MakeInteriorQp(MakeRiccati())
             : is_small || std::holds_alternative<DenseLayout>(info.layout)
                 ? MakeInteriorQp(MakeDenseLdl(), 1e-9)
                 : MakeInteriorQp(MakeMumps(), 1e-9);
  } else {
    convex = MakeQpBackend(options.backend);
  }
  if (!convex.ok()) return convex.status();
  const bool by_stages = is_interior && has_stages;
  if (by_stages || !is_small) {
    const auto* shift = std::get_if<Shift>(&config.convexification);
    const auto* exact = std::get_if<ExactHessian>(&config.curvature);
    return std::make_unique<QpStepSolver>(
        std::make_unique<ShiftedQp>(*std::move(convex),
                                    shift != nullptr ? *shift : Shift{},
                                    /*convex_matrix=*/!by_stages),
        // Without curvature, most sets of active constraints have no minimum.
        /*polish=*/options.equality_step &&
            !std::holds_alternative<ZeroCurvature>(config.curvature),
        evaluator,
        exact != nullptr && exact->fall_back != HessianFallback::kShift,
        is_interior && !has_stages ? kInteriorTolerance : kQpTolerance);
  }
  // Each steps in where the other fails.
  return std::make_unique<QpStepSolver>(
      std::make_unique<NonconvexQp>(
          *std::move(convex),
          options.backend == QpBackendType::kPiqp ? MakeDaqp() : MakePiqp(),
          NonconvexQpOptions{.equality_step = options.equality_step,
                             .needs_descent = needs_descent}),
      /*polish=*/false, evaluator);
}

}  // namespace slop
