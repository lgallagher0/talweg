// Steps from one KKT system, and how they are applied.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <variant>

#include "slop/algorithms/ddp/box.h"
#include "slop/solver/newton.h"

namespace slop {
namespace {

constexpr double kDualRegularization = 1e-8;
// Rounds of Formulation::PlanActiveSet per step.
constexpr int kMaxPlans = 5;

class KktStepSolver final : public StepSolver {
 public:
  KktStepSolver(const SolverConfig& config, const Evaluator& evaluator)
      : corrected_{.objective = 0.0, .rows = {}} {
    if (const auto* s = std::get_if<Shift>(&config.convexification)) {
      shift_options_ = *s;
      may_shift_ =
          !std::holds_alternative<LevenbergMarquardt>(config.mechanism);
    }
    if (const auto* lm = std::get_if<LevenbergMarquardt>(&config.mechanism)) {
      damping_floor_ = lm->floor;
    }
    const ProblemInfo& info = evaluator.info();
    if (UsesBoxControls(config)) box_ = std::make_unique<BoxSweep>(info);
    system_.jacobian = &evaluator.derivatives().jacobian;
    system_.Reset();
    base_diagonal_.setZero(info.num_steps);
    rhs_.setZero(info.num_steps + info.num_rows);
    solution_ = rhs_;
    corrected_rhs_ = rhs_;
    corrected_solution_ = rhs_;
    corrected_.rows.setZero(info.num_rows);
  }

  void Reset() override {
    last_shift_ = 0.0;
    needed_dual_ = 0;
    factored_ = false;
  }

  StepStatus Prepare(SolverState& state) override {
    HessianView view;
    if (!state.hessian_model->Evaluate(state, &view)) {
      return StepStatus::kFailed;
    }
    view_ = view;
    system_.hessian = view.matrix;
    system_.low_rank = view.low_rank;
    system_.dual_regularization = 0.0;
    state.formulation->PlanActiveSet(state.current.iterate,
                                     state.current.values, nullptr);
    Build(state);
    has_exact_rows_ = std::find(system_.kinds.begin(), system_.kinds.end(),
                                RowKind::kExact) != system_.kinds.end();
    // Rows that depended on each other at the last two points probably still
    // do, and refinement makes up for guessing wrong. Saves factorizations on
    // problems with dependent constraints, such as BIGBANK from CUTEst.
    if (needed_dual_ >= 2) system_.dual_regularization = kDualRegularization;
    factored_ = false;
    return StepStatus::kOk;
  }

  StepStatus Compute(const StepRequest& request, SolverState& state,
                     Step* step) override {
    const double min_shift = may_shift_ ? request.min_shift : 0.0;
    if (!factored_ || request.damping != damping_ || min_shift != min_shift_) {
      damping_ = request.damping;
      min_shift_ = min_shift;
      const StepStatus status = Factor(state);
      if (status != StepStatus::kOk) return status;
      factored_ = true;
    }
    const Point& at = state.current;
    Complete(state, at.values, solution_, products_, step);
    return PlanActiveSet(state, step);
  }

  StepStatus Correct(const ConstVectorRef& rows, SolverState& state,
                     Step* step) override {
    const Point& at = state.current;
    corrected_.objective = at.values.objective;
    const auto& treatments = state.formulation->treatments();
    for (Index i = 0; i < rows.size(); ++i) {
      const RowMethod method = treatments[i].method;
      corrected_.rows[i] = method == RowMethod::kExact ||
                                   method == RowMethod::kAugmentedLagrangian
                               ? rows[i]
                               : at.values.rows[i];
    }
    state.formulation->BuildKkt(at.iterate, corrected_,
                                state.evaluator->derivatives(), nullptr,
                                corrected_rhs_);
    Solve(state, corrected_rhs_, corrected_solution_, &corrected_products_);
    if (!corrected_solution_.allFinite()) return StepStatus::kFailed;
    Complete(state, corrected_, corrected_solution_, corrected_products_, step);
    return StepStatus::kOk;
  }

 private:
  void Build(const SolverState& state) {
    const double dual_regularization = system_.dual_regularization;
    state.formulation->BuildKkt(state.current.iterate, state.current.values,
                                state.evaluator->derivatives(), &system_, rhs_);
    system_.dual_regularization = dual_regularization;
    system_.diagonal.array() += view_.identity;
    base_diagonal_ = system_.diagonal;
  }

  // Solves again while the step switches terms of the inner problem on or off.
  // That costs factorizations, but no evaluations.
  StepStatus PlanActiveSet(SolverState& state, Step* step) {
    const Point& at = state.current;
    const auto solve_again = [&] {
      Build(state);
      const StepStatus status = Factor(state);
      if (status == StepStatus::kOk) {
        Complete(state, at.values, solution_, products_, step);
      }
      return status;
    };
    bool planned = false;
    for (int k = 0; k < kMaxPlans && state.formulation->PlanActiveSet(
                                         at.iterate, at.values, step);
         ++k) {
      planned = true;
      if (const StepStatus status = solve_again(); status != StepStatus::kOk) {
        return status;
      }
    }
    // An unfinished plan may not lead downhill. The original step does, if the
    // model is convex.
    if (planned && !IsDescent(state, *step)) {
      state.formulation->PlanActiveSet(at.iterate, at.values, nullptr);
      return solve_again();
    }
    return StepStatus::kOk;
  }

  // Whether phi + nu * theta falls along the step, nu being the step's largest
  // multiplier of an exact row. Newton steps on a convex model fulfill this.
  static bool IsDescent(const SolverState& state, const Step& step) {
    const auto& treatments = state.formulation->treatments();
    double nu = 0.0;
    for (size_t i = 0; i < treatments.size(); ++i) {
      if (treatments[i].method != RowMethod::kExact) continue;
      nu = std::max(nu,
                    std::abs(state.current.iterate.lambda[i] + step.lambda[i]));
    }
    const double reduction =
        state.current.measures.infeasibility - step.model.infeasibility;
    return step.model.linear < nu * reduction;
  }

  // Finds the shift and dual regularization that make the matrix usable, and
  // solves for the step.
  StepStatus Factor(SolverState& state) {
    shift_ = min_shift_;
    system_.same_rows = false;
    bool changed_dual = false;
    while (true) {
      if (std::chrono::steady_clock::now() >= state.deadline) {
        return StepStatus::kFailed;
      }
      SetDiagonal(state);
      FactorStatus status;
      {
        const TimeLedger::Scope scope(state.ledger,
                                      TimeCategory::kLinearAlgebra);
        if (box_) {
          ++state.stats->factorizations;
          status =
              box_->Solve(system_, rhs_, state.current.iterate.x, solution_)
                  ? FactorStatus::kOk
                  : FactorStatus::kWrongInertia;
        } else
          status = state.kkt_solver->Factor(system_).status;
        system_.same_rows = true;
      }
      if (status == FactorStatus::kFailed) return StepStatus::kFailed;
      const bool can_regularize =
          has_exact_rows_ && system_.dual_regularization == 0.0;
      if (status == FactorStatus::kOk) {
        if (box_) {
          ++state.stats->linear_solves;
          break;
        }
        Solve(state, rhs_, solution_, &products_);
        if (solution_.allFinite()) break;
        status = FactorStatus::kSingular;
      }
      if (status == FactorStatus::kSingular && can_regularize) {
        system_.dual_regularization = kDualRegularization;
        system_.same_rows = false;
        changed_dual = true;
        continue;
      }
      const bool shifted = !may_shift_ || shift_ >= shift_options_.initial;
      if (state.hessian_model->Simplify(state, shifted)) {
        shift_ = min_shift_;
        continue;
      }
      if (!may_shift_) return StepStatus::kIndefinite;
      if (shift_ == 0.0) {
        shift_ = last_shift_ == 0.0
                     ? shift_options_.initial
                     : std::max(shift_options_.min,
                                last_shift_ / shift_options_.shrink);
      } else {
        shift_ *=
            last_shift_ == 0.0 ? Shift::kFirstGrowth : shift_options_.growth;
      }
      if (!(shift_ <= shift_options_.max)) return StepStatus::kFailed;
    }
    if (shift_ > min_shift_) last_shift_ = shift_;
    if (changed_dual) {
      ++needed_dual_;
    } else if (system_.dual_regularization == 0.0) {
      needed_dual_ = 0;
    }
    state.stats->max_regularization =
        std::max(state.stats->max_regularization, shift_);
    return StepStatus::kOk;
  }

  void SetDiagonal(const SolverState& state) {
    system_.diagonal = base_diagonal_;
    if (shift_ > 0.0) {
      system_.diagonal.array() +=
          shift_ / state.evaluator->info().step_size.array().square();
    }
    if (damping_ > 0.0) {
      system_.diagonal.array() +=
          damping_ *
          state.evaluator->derivatives().gauss_newton_diagonal.array().max(
              damping_floor_);
    }
  }

  void Solve(SolverState& state, const Eigen::VectorXd& rhs,
             Eigen::VectorXd& solution, KktProducts* products) {
    if (state.observers != nullptr &&
        state.observers->wants(Interest::kSubproblems)) {
      state.observers->OnSubproblem(
          {.iteration = state.stats->iterations, .kkt = &system_, .rhs = &rhs});
    }
    const TimeLedger::Scope scope(state.ledger, TimeCategory::kLinearAlgebra);
    state.kkt_solver->Solve(rhs, solution, products);
  }

  void Complete(const SolverState& state, const Values& values,
                const Eigen::VectorXd& solution, const KktProducts& products,
                Step* step) {
    step->dx = solution.head(system_.num_steps());
    step->lambda = solution.tail(system_.num_rows());
    state.formulation->CompleteStep(state.current.iterate, values,
                                    state.evaluator->derivatives(), view_, step,
                                    box_ ? nullptr : &products);
    step->at_radius = false;
    step->shift = shift_;
    step->box_gains = box_ ? &box_->gains() : nullptr;
    step->kkt_solver = box_ ? nullptr : state.kkt_solver;
  }

  std::unique_ptr<BoxSweep> box_;
  Shift shift_options_;
  bool may_shift_ = false;
  double damping_floor_ = 0.0;

  KktSystem system_;
  HessianView view_;
  Eigen::VectorXd base_diagonal_;  // Without shift and damping.
  Eigen::VectorXd rhs_;
  Eigen::VectorXd solution_;
  KktProducts products_;  // Of solution_.
  Values corrected_;
  Eigen::VectorXd corrected_rhs_;
  Eigen::VectorXd corrected_solution_;
  KktProducts corrected_products_;
  bool has_exact_rows_ = false;
  // Whether system_ is factored for damping_ and min_shift_, and solution_ is
  // its solution.
  bool factored_ = false;
  double damping_ = 0.0;
  double shift_ = 0.0;
  double min_shift_ = 0.0;   // Of the last request.
  double last_shift_ = 0.0;  // The last one that was needed and worked.
  int needed_dual_ = 0;      // Points in a row with dependent rows.
};

class LinearStepApplier final : public StepApplier {
 public:
  bool Apply(const Point& current, const Step& step, double primal, double dual,
             Evaluator& evaluator, Iterate* trial) override {
    dx_ = primal * step.dx;
    evaluator.Integrate(current.iterate.x, dx_, trial->x);
    MoveAllButX(current.iterate, step, primal, dual, trial);
    return true;
  }

 private:
  Eigen::VectorXd dx_;
};

}  // namespace

void MoveAllButX(const Iterate& at, const Step& step, double primal,
                 double dual, Iterate* trial) {
  trial->slack = at.slack + primal * step.slack;
  trial->above = at.above + primal * step.above;
  trial->below = at.below + primal * step.below;
  trial->lambda = at.lambda + primal * step.lambda;
  trial->slack_z_lower = at.slack_z_lower + dual * step.slack_z_lower;
  trial->slack_z_upper = at.slack_z_upper + dual * step.slack_z_upper;
  trial->above_z = at.above_z + dual * step.above_z;
  trial->below_z = at.below_z + dual * step.below_z;
  trial->z_lower = at.z_lower + dual * step.z_lower;
  trial->z_upper = at.z_upper + dual * step.z_upper;
}

std::unique_ptr<StepSolver> MakeKktStepSolver(const SolverConfig& config,
                                              const Evaluator& evaluator) {
  return std::make_unique<KktStepSolver>(config, evaluator);
}

std::unique_ptr<StepApplier> MakeLinearStep() {
  return std::make_unique<LinearStepApplier>();
}

void EstimateMultipliers(SolverState& state) {
  constexpr double kLargest = 1e3;  // As in Waechter and Biegler (2006).
  const ProblemInfo& info = state.evaluator->info();
  const Derivatives& derivatives = state.evaluator->derivatives();
  Iterate& it = state.current.iterate;
  const auto& treatments = state.formulation->treatments();
  const Index n = info.num_steps;

  it.lambda.setZero();
  KktSystem& system = state.scratch_system;
  system.hessian = nullptr;
  system.low_rank = nullptr;
  system.jacobian = &derivatives.jacobian;
  system.Reset();
  // In other units of the variables, the estimate must stay the same.
  system.diagonal = info.step_size.array().square().inverse();
  Eigen::VectorXd& rhs = state.scratch_rhs;
  rhs.resize(n + info.num_rows);
  state.formulation->LagrangianGradient(it, derivatives, rhs.head(n));
  rhs.head(n) *= -1.0;
  if (std::find(info.fixed.begin(), info.fixed.end(), 1) != info.fixed.end()) {
    system.pinned = info.fixed;
    for (Index j = 0; j < n; ++j) {
      if (info.fixed[j]) rhs[j] = 0.0;
    }
  }
  bool any = false;
  for (Index i = 0; i < info.num_rows; ++i) {
    const RowTreatment& row = treatments[i];
    rhs[n + i] = 0.0;
    if (row.method != RowMethod::kExact || row.elastic ||
        (info.row_type[i] == RowType::kInequality && !row.barrier)) {
      system.kinds[i] = RowKind::kInactive;
      continue;
    }
    any = true;
    if (row.barrier) {
      // The slack's own equation is slack_z_upper - slack_z_lower - lambda = 0.
      system.kinds[i] = RowKind::kRegularized;
      system.d[i] = 1.0;
      rhs[n + i] = it.slack_z_lower[i] - it.slack_z_upper[i];
    }
  }
  if (!any) return;

  const TimeLedger::Scope scope(state.ledger, TimeCategory::kLinearAlgebra);
  FactorStatus status = state.kkt_solver->Factor(system).status;
  if (status == FactorStatus::kSingular) {
    system.dual_regularization = kDualRegularization;
    status = state.kkt_solver->Factor(system).status;
  }
  if (status != FactorStatus::kOk) return;
  Eigen::VectorXd& solution = state.scratch_solution;
  solution.resize(rhs.size());
  state.kkt_solver->Solve(rhs, solution);
  const auto lambda = solution.tail(info.num_rows);
  double largest = lambda.lpNorm<Eigen::Infinity>();
  if (info.ocp != nullptr) {
    // Initial rows and dynamics have the units of a state.
    const auto& stages = info.ocp->stages;
    largest = 0.0;
    const OcpProblem* problem = state.evaluator->ocp_problem();
    for (Index i = 0; i < info.ocp->num_initial_rows; ++i) {
      const double size = problem == nullptr
                              ? 1.0
                              : info.step_size[problem->initial_fixed()[i]];
      largest = std::max(largest, std::abs(lambda[i]) * size);
    }
    for (size_t k = 0; k < stages.size(); ++k) {
      const StageOffsets& s = stages[k];
      largest =
          std::max(largest, lambda.segment(s.constraints, s.num_constraints)
                                .lpNorm<Eigen::Infinity>());
      if (s.num_dynamics == 0) continue;
      largest = std::max(largest, lambda.segment(s.dynamics, s.num_dynamics)
                                      .cwiseProduct(info.step_size.segment(
                                          stages[k + 1].x, s.num_dynamics))
                                      .lpNorm<Eigen::Infinity>());
    }
  }
  if (lambda.allFinite() && largest <= kLargest) {
    it.lambda = lambda;
  }
}

}  // namespace slop
