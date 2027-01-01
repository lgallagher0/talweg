// Restoration and elastic mode for exact inequalities: a nested loop on
//
//   minimize  objective * f(x) + weight * (sum of the violations)
//
// with every row as a soft L1 row of the QP. Restoration drops the objective.
// It first tries with dynamics and initial rows still hard, as restoration for
// the barrier does: the QP can then use them to convexify its Hessian.
// Elastic mode keeps the objective, and raises the weight as long as that leads
// to an infeasible point. At the largest weight it goes on as restoration. Both
// return to the original method as soon as it accepts the point.

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

#include "slop/algorithms/globalization/filter.h"
#include "slop/algorithms/sqp/sqp.h"
#include "slop/qp/qp_backend.h"
#include "slop/solver/convergence.h"
#include "slop/solver/infeasibility.h"
#include "slop/solver/newton.h"

namespace slop {
namespace {

struct Weights {
  double objective = 0.0;
  double violation = 1.0;
  double growth = 1.0;
  double max_violation = 1.0;
};

class ObjectiveWeight final : public ConstraintHandler {
 public:
  explicit ObjectiveWeight(double weight) : weight_(weight) {}
  void Initialize(const Trajectory*, const Values&, Iterate*) override {}
  double objective_weight() const override { return weight_; }
  void AddMeasures(const Iterate&, const Values&, Measures*) const override {}
  void AddKkt(const Iterate&, const Values&, KktSystem*,
              VectorRef) const override {}
  void CompleteStep(const Iterate&, const Values&, Step*) const override {}

 private:
  double weight_;
};

class L1Relaxation final : public RelaxationMethod {
 public:
  // `without_objective` goes on where the largest weight leads to an infeasible
  // point.
  L1Relaxation(const Weights& weights, double required_reduction,
               int max_iterations, const SolverConfig& config,
               std::unique_ptr<RelaxationMethod> without_objective = nullptr)
      : weights_(weights),
        required_reduction_(required_reduction),
        max_iterations_(max_iterations),
        config_(config),
        without_objective_(std::move(without_objective)) {}

  RelaxationStatus Run(SolverState& outer) override {
    if (!(outer.current.measures.infeasibility > 0.0)) {
      return RelaxationStatus::kFailed;
    }
    outer.acceptance->StartRestoration(outer.current.measures);
    if (mechanism_ == nullptr && !SetUp(outer)) {
      return RelaxationStatus::kFailed;
    }
    const double radius = outer.radius;
    if (weights_.objective == 0.0 && HasStructure(outer)) {
      Outcome outcome;
      const RelaxationStatus status =
          Minimize(weights_.violation, radius, /*relax_all=*/false,
                   outer.current, outer, &outcome);
      if (status == RelaxationStatus::kReturned ||
          status == RelaxationStatus::kOutOfBudget) {
        return status;
      }
      // The first attempt left its own derivatives behind.
      if (!outer.evaluator->EvaluateDerivatives(outer.current.iterate.x)) {
        return RelaxationStatus::kFailed;
      }
    }
    return RelaxAll(radius, outer);
  }

 private:
  // Where Minimize ended, if it did not return to the original method.
  struct Outcome {
    Point point;
    Eigen::VectorXd gradient;
    KktResiduals residuals;
  };

  static bool HasStructure(const SolverState& outer) {
    const ProblemInfo& info = outer.evaluator->info();
    for (Index i = 0; i < info.num_rows; ++i) {
      if (info.role(i) != RowRole::kConstraint) return true;
    }
    return false;
  }

  RelaxationStatus RelaxAll(double radius, SolverState& outer) {
    Point at = outer.current;
    for (double weight = weights_.violation;; weight *= weights_.growth) {
      Outcome outcome;
      const RelaxationStatus status =
          Minimize(weight, radius, /*relax_all=*/true, at, outer, &outcome);
      if (status != RelaxationStatus::kLocallyInfeasible ||
          !(weight * weights_.growth <= weights_.max_violation) ||
          weights_.growth <= 1.0) {
        if (status == RelaxationStatus::kLocallyInfeasible) {
          Point& current = outer.current;
          if (without_objective_ != nullptr) {
            // However large the weight, the objective still pulls. Only a
            // minimum of the violation alone proves anything.
            current.iterate.x = std::move(outcome.point.iterate.x);
            current.values = std::move(outcome.point.values);
            outer.formulation->UpdateSlacks(current.values, &current.iterate);
            current.measures =
                outer.formulation->Measure(current.iterate, current.values);
            outer.residuals = UpdateResiduals(current, &outer);
            return without_objective_->Run(outer);
          }
          current = std::move(outcome.point);
          outer.lagrangian_gradient = std::move(outcome.gradient);
          outer.residuals = outcome.residuals;
        }
        return status;
      }
      at = std::move(outcome.point);
      radius = outer.radius;
    }
  }

  bool SetUp(const SolverState& outer) {
    SolverConfig config = config_;
    auto* exact = std::get_if<ExactHessian>(&config.curvature);
    if (exact != nullptr && weights_.objective == 0.0) {
      exact->fall_back = HessianFallback::kGaussNewton;
    }
    hessian_model_ = MakeHessianModel(config, *outer.evaluator);
    // QP solvers must not change which rows are soft, so each attempt has one.
    for (auto& step_solver : step_solvers_) {
      auto made = MakeQpStepSolver(config_, *outer.evaluator);
      if (!made.ok()) return false;
      step_solver = *std::move(made);
    }
    applier_ = MakeLinearStep();
    const auto* region = std::get_if<TrustRegion>(&config_.mechanism);
    mechanism_ = MakeTrustRegion(region != nullptr ? *region : TrustRegion{});
    acceptance_ = MakeFilter(Filter{});
    return true;
  }

  // Works from `at`, where the derivatives are. kLocallyInfeasible means that
  // the sum of violations, with this weight, has a minimum at an infeasible
  // point.
  RelaxationStatus Minimize(double weight, double radius, bool relax_all,
                            const Point& at, SolverState& outer,
                            Outcome* outcome) {
    const ProblemInfo& info = outer.evaluator->info();
    std::vector<RowTreatment> rows = outer.formulation->treatments();
    for (Index i = 0; i < info.num_rows; ++i) {
      RowTreatment& row = rows[i];
      if (row.method == RowMethod::kExact) {
        if (!relax_all && info.role(i) != RowRole::kConstraint) continue;
        row = {.method = RowMethod::kPenalized, .weight = weight};
      } else if (weights_.objective == 0.0) {
        row = {.method = RowMethod::kFree};  // Soft rows cannot be violated.
      }
    }
    std::vector<std::unique_ptr<ConstraintHandler>> handlers;
    handlers.push_back(std::make_unique<ObjectiveWeight>(weights_.objective));
    Formulation formulation(&info, std::move(rows), std::move(handlers));

    SolverState inner = outer;  // Shares the first group of pointers.
    inner.formulation = &formulation;
    inner.hessian_model = hessian_model_.get();
    inner.step_solver = step_solvers_[relax_all].get();
    inner.applier = applier_.get();
    inner.mechanism = mechanism_.get();
    inner.acceptance = acceptance_.get();
    inner.relaxation = nullptr;
    inner.in_restoration = true;
    inner.current = at;
    inner.radius = radius;
    Start(&inner);

    const int first = inner.stats->iterations;
    bool converged = false;
    bool too_long = false;
    const LoopStatus status = RunLoop(inner, [&](SolverState& state) {
      if (state.stats->iterations == first) return false;
      // While the trust region cuts steps short, longer ones may gain more: a
      // slope of 1e-6 still closes a gap of 1, over a distance of 1e6.
      converged = !state.step.at_radius && IsStationary(state, weight);
      too_long = state.stats->iterations - first >= max_iterations_;
      // From a stationary point the original method may still find a way.
      if ((converged || too_long || IsConsistent(state)) &&
          MayReturn(outer, state)) {
        too_long = false;
        converged = false;
        return true;
      }
      return converged || too_long;
    });
    outer.stop = inner.stop;
    outer.failure = std::move(inner.failure);
    outer.step_length = inner.step_length;
    outer.radius = inner.radius;
    if (status == LoopStatus::kStopped) return RelaxationStatus::kOutOfBudget;
    if (status == LoopStatus::kDone && !converged && !too_long) {
      return RelaxationStatus::kReturned;
    }
    const bool stuck =
        converged || IsInfeasibleStationary(
                         info, inner.current, outer.evaluator->derivatives(),
                         inner.residuals, config_.tolerances);
    if (stuck && inner.residuals.primal > config_.tolerances.primal) {
      *outcome = {.point = std::move(inner.current),
                  .gradient = std::move(inner.lagrangian_gradient),
                  .residuals = inner.residuals};
      return RelaxationStatus::kLocallyInfeasible;
    }
    return RelaxationStatus::kFailed;
  }

  void Start(SolverState* inner) {
    Point& at = inner->current;
    Iterate& it = at.iterate;
    const auto& rows = inner->formulation->treatments();
    inner->formulation->UpdateSlacks(at.values, &it);
    for (size_t i = 0; i < rows.size(); ++i) {
      if (rows[i].method != RowMethod::kPenalized) {
        it.lambda[i] = 0.0;
        continue;
      }
      // The derivative of the penalty, where it has one.
      const double w = rows[i].weight;
      const double r = it.Residual(at.values, i);
      if (r != 0.0) {
        it.lambda[i] = std::copysign(w, r);
      } else {
        it.lambda[i] =
            weights_.objective == 0.0 ? 0.0 : std::clamp(it.lambda[i], -w, w);
      }
    }
    if (weights_.objective == 0.0) {
      it.z_lower.setZero();
      it.z_upper.setZero();
    }
    at.measures = inner->formulation->Measure(it, at.values);
    hessian_model_->Reset();
    inner->step_solver->Reset();
    mechanism_->Reset();
    acceptance_->Reset(at.measures);
  }

  // Whether the last step fulfilled the linearized constraints. If not, the QP
  // of the original method probably has no solution within the radius here, and
  // would call restoration again at once. This is the rule of Fletcher and
  // Leyffer (2002).
  bool IsConsistent(const SolverState& inner) const {
    if (inner.residuals.primal <= config_.tolerances.primal) return true;
    const ProblemInfo& info = inner.evaluator->info();
    const auto& rows = inner.formulation->treatments();
    const Eigen::VectorXd& c = inner.trial.values.rows;  // Before the step.
    double before = 0.0;
    double after = 0.0;
    for (Index i = 0; i < info.num_rows; ++i) {
      if (rows[i].method != RowMethod::kPenalized) continue;
      const auto violation = [&](double value) {
        return std::max(
            {0.0, info.row_lower[i] - value, value - info.row_upper[i]});
      };
      before += violation(c[i]);
      after += violation(c[i] + inner.step.jacobian_dx[i]);
    }
    return after <= 1e-6 * before;
  }

  // Whether the original method can go on from restoration's point. Leaves the
  // point in outer.trial.
  bool MayReturn(SolverState& outer, const SolverState& inner) const {
    Point& trial = outer.trial;
    trial.iterate = outer.current.iterate;
    trial.iterate.x = inner.current.iterate.x;
    trial.values = inner.current.values;
    outer.formulation->UpdateSlacks(trial.values, &trial.iterate);
    trial.measures = outer.formulation->Measure(trial.iterate, trial.values);
    return trial.measures.infeasibility <=
               required_reduction_ * outer.current.measures.infeasibility &&
           outer.acceptance->AcceptsAfterRestoration(outer.current.measures,
                                                     trial.measures);
  }

  // The first-order conditions of the nested problem, relative to the weight.
  bool IsStationary(const SolverState& state, double weight) const {
    const ProblemInfo& info = state.evaluator->info();
    const Iterate& it = state.current.iterate;
    const double tolerance = config_.tolerances.dual * std::max(1.0, weight);
    const auto& rows = state.formulation->treatments();
    for (Index j = 0; j < info.num_steps; ++j) {
      if (info.fixed[j]) continue;
      if (!(std::abs(state.lagrangian_gradient[j]) <= tolerance)) return false;
      const double x =
          info.point_of_step[j] < 0 ? 0.0 : it.x[info.point_of_step[j]];
      if (it.z_upper[j] * (info.upper[j] - x) > tolerance ||
          it.z_lower[j] * (x - info.lower[j]) > tolerance) {
        return false;
      }
    }
    for (Index i = 0; i < info.num_rows; ++i) {
      const double r = it.Residual(state.current.values, i);
      if (rows[i].method != RowMethod::kPenalized) continue;
      // Where r is not 0, lambda is the derivative of the penalty.
      if (rows[i].weight * std::abs(r) - it.lambda[i] * r > tolerance) {
        return false;
      }
      if (r != 0.0 || info.row_type[i] != RowType::kInequality) continue;
      if (!(Complementarity(it.lambda[i], state.current.values.rows[i],
                            info.row_lower[i],
                            info.row_upper[i]) <= tolerance)) {
        return false;
      }
    }
    return true;
  }

  Weights weights_;
  double required_reduction_;
  int max_iterations_;
  SolverConfig config_;
  std::unique_ptr<RelaxationMethod> without_objective_;
  std::unique_ptr<HessianModel> hessian_model_;
  std::unique_ptr<StepSolver> step_solvers_[2];  // By relax_all.
  std::unique_ptr<StepApplier> applier_;
  std::unique_ptr<StepMechanism> mechanism_;
  std::unique_ptr<StepAcceptance> acceptance_;
};

}  // namespace

std::unique_ptr<RelaxationMethod> MakeQpRestoration(
    const Restoration& options, const SolverConfig& config) {
  return std::make_unique<L1Relaxation>(Weights{}, options.required_reduction,
                                        options.max_iterations, config);
}

std::unique_ptr<RelaxationMethod> MakeElastic(const Elastic& options,
                                              const SolverConfig& config) {
  const Restoration limits;
  return std::make_unique<L1Relaxation>(
      Weights{.objective = 1.0,
              .violation = options.initial_weight,
              .growth = options.growth,
              .max_violation = options.max_weight},
      limits.required_reduction, limits.max_iterations, config,
      MakeQpRestoration(limits, config));
}

}  // namespace slop
