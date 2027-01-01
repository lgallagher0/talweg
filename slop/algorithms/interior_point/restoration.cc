// Restoration for the barrier, following section 3.3 of Waechter and Biegler
// (2006): a nested loop that solves
//
//   minimize    weight * sum (above + below) + zeta / 2 * |D (x - x_R)|^2
//   subject to  c(x) - slack - above + below = 0, and the original bounds
//
// with the same barrier. Here c(x) has the hard rows only. Soft rows cannot be
// violated, so they are free, as in the restoration of SQP. When the original
// method goes on, their slacks and elastics start again from the new x.
//
// Dynamics stay hard at first. Where that gets stuck,
// often because they are what is violated, a second attempt from the same point
// relaxes them too. The given initial state is never relaxed. If the second one
// does not work out either, but the first found a minimum of the violation
// along the dynamics, the problem is infeasible there.

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "slop/algorithms/globalization/filter.h"
#include "slop/algorithms/interior_point/barrier_handler.h"
#include "slop/algorithms/interior_point/interior_point.h"
#include "slop/solver/convergence.h"
#include "slop/solver/newton.h"

namespace slop {
namespace {

constexpr double kViolationWeight = 1000.0;

// Restoration works on these rows, and leaves all others to the original
// method.
bool IsHard(const RowTreatment& row) {
  return row.method == RowMethod::kExact && !row.elastic;
}

// The barrier with the objective of restoration in place of f.
class RestorationHandler final : public BarrierHandler {
 public:
  RestorationHandler(const Barrier& barrier, const Tolerances& tolerances,
                     const ProblemInfo& info, const Evaluator& evaluator,
                     const std::vector<RowTreatment>& treatments,
                     double proximity, const Eigen::VectorXd& reference)
      : BarrierHandler(barrier, tolerances, info, treatments),
        info_(info),
        evaluator_(evaluator),
        subproblem_tolerance_(barrier.subproblem_tolerance),
        proximity_(proximity),
        reference_(reference),
        weights_(info.num_steps),
        move_(info.num_steps) {
    for (Index j = 0; j < info.num_steps; ++j) {
      const Index p = info.point_of_step[j];
      const double size = p < 0 ? 1.0 : std::max(1.0, std::abs(reference[p]));
      weights_[j] = info.fixed[j] ? 0.0 : 1.0 / (size * size);
    }
  }

  double objective_weight() const override { return 0.0; }

  void AddMeasures(const Iterate& it, const Values& values,
                   Measures* measures) const override {
    BarrierHandler::AddMeasures(it, values, measures);
    measures->objective += 0.5 * zeta() * Move(it).cwiseAbs2().dot(weights_);
  }

  void AddKkt(const Iterate& it, const Values& values, KktSystem* system,
              VectorRef rhs) const override {
    BarrierHandler::AddKkt(it, values, system, rhs);
    rhs.head(info_.num_steps) -= zeta() * Move(it).cwiseProduct(weights_);
    if (system != nullptr) system->diagonal += zeta() * weights_;
  }

  void CompleteStep(const Iterate& it, const Values& values,
                    Step* step) const override {
    BarrierHandler::CompleteStep(it, values, step);
    step->model.linear +=
        zeta() * Move(it).cwiseProduct(weights_).dot(step->dx);
    step->model.quadratic += zeta() * step->dx.cwiseAbs2().dot(weights_);
  }

  bool Update(const ConstVectorRef& gradient, const Values& values,
              Iterate* it) override {
    return BarrierHandler::Update(WithProximity(gradient, *it), values, it);
  }

  // The objective is not f, so its scale does not count.
  double FinalMu() const override {
    return BarrierHandler::FinalMu() / info_.objective_scale;
  }

  // Whether the last inner problem is solved.
  bool Converged(const ConstVectorRef& gradient, const Values& values,
                 const Iterate& it) const {
    return mu() <= FinalMu() && Error(WithProximity(gradient, it), values, it,
                                      mu()) <= subproblem_tolerance_ * mu();
  }

 private:
  double zeta() const { return proximity_ * std::sqrt(mu()); }
  const Eigen::VectorXd& Move(const Iterate& it) const {
    evaluator_.Difference(reference_, it.x, move_);
    return move_;
  }
  Eigen::VectorXd WithProximity(const ConstVectorRef& gradient,
                                const Iterate& it) const {
    return gradient + zeta() * Move(it).cwiseProduct(weights_);
  }

  const ProblemInfo& info_;
  const Evaluator& evaluator_;
  double subproblem_tolerance_;
  double proximity_;
  Eigen::VectorXd reference_;  // x_R
  Eigen::VectorXd weights_;    // The squares of D.
  mutable Eigen::VectorXd move_;
};

// When restoration itself finds no step: moves the elastics to their best
// values for the current x and slacks. Fails if they are there already.
class ElasticReset final : public RelaxationMethod {
 public:
  explicit ElasticReset(const BarrierHandler* barrier) : barrier_(barrier) {}

  RelaxationStatus Run(SolverState& state) override {
    state.trial = state.current;
    barrier_->SetElastics(state.trial.values, &state.trial.iterate);
    state.trial.measures =
        state.formulation->Measure(state.trial.iterate, state.trial.values);
    const Measures& now = state.current.measures;
    const Measures& next = state.trial.measures;
    const double least = 1e-8 * std::max(1.0, std::abs(now.objective));
    if (next.infeasibility <= now.infeasibility &&
        next.objective <= now.objective - least) {
      return RelaxationStatus::kReturned;
    }
    if (next.infeasibility <= 0.5 * now.infeasibility &&
        now.infeasibility > 1e-8) {
      return RelaxationStatus::kReturned;
    }
    return RelaxationStatus::kFailed;
  }

 private:
  const BarrierHandler* barrier_;
};

class BarrierRestoration final : public RelaxationMethod {
 public:
  BarrierRestoration(const Restoration& options, const SolverConfig& config)
      : options_(options), config_(config) {}

  RelaxationStatus Run(SolverState& outer) override {
    const ProblemInfo& info = outer.evaluator->info();
    outer.acceptance->StartRestoration(outer.current.measures);
    bool has_dynamics = false;
    for (Index i = 0; i < info.num_rows; ++i) {
      has_dynamics |= info.role(i) == RowRole::kDynamics;
    }
    std::optional<Minimum> along_dynamics;
    if (has_dynamics) {
      const RelaxationStatus status =
          Attempt(outer, /*relax_all=*/false, &along_dynamics);
      if (status == RelaxationStatus::kReturned ||
          status == RelaxationStatus::kOutOfBudget) {
        return status;
      }
      // The first attempt left its own derivatives behind.
      if (!outer.evaluator->EvaluateDerivatives(outer.current.iterate.x)) {
        return RelaxationStatus::kFailed;
      }
    }
    std::optional<Minimum> minimum;
    const RelaxationStatus status =
        Attempt(outer, /*relax_all=*/true, &minimum);
    if (status != RelaxationStatus::kFailed) return status;
    if (!minimum.has_value()) minimum = std::move(along_dynamics);
    if (!minimum.has_value()) return RelaxationStatus::kFailed;
    // The multipliers prove that the violation cannot be reduced.
    outer.current = std::move(minimum->point);
    outer.lagrangian_gradient = std::move(minimum->gradient);
    outer.residuals = minimum->residuals;
    return RelaxationStatus::kLocallyInfeasible;
  }

 private:
  // An infeasible point where the violation of the relaxed rows has a minimum.
  struct Minimum {
    Point point;
    Eigen::VectorXd gradient;
    KktResiduals residuals;
  };

  // Leaves outer.current alone. If this fails at a minimum, says where.
  RelaxationStatus Attempt(SolverState& outer, bool relax_all,
                           std::optional<Minimum>* minimum) {
    const ProblemInfo& info = outer.evaluator->info();
    outer.formulation->SaveParameters(&outer.parameters);
    const double outer_mu = outer.parameters.barrier;

    // Everything here depends on the point, or on the scaling.
    std::vector<RowTreatment> rows = HardRows(outer, relax_all);
    // Equations alone need no barrier, but their violations do.
    const auto* given = std::get_if<Barrier>(&outer.config->inequalities);
    const Barrier barrier = given != nullptr ? *given : Barrier{};
    auto owned = std::make_unique<RestorationHandler>(
        barrier, config_.tolerances, info, *outer.evaluator, rows,
        options_.proximity, outer.current.iterate.x);
    RestorationHandler* handler = owned.get();
    BarrierHandler soft_rows(barrier, config_.tolerances, info,
                             SoftRows(outer));
    std::vector<std::unique_ptr<ConstraintHandler>> handlers;
    handlers.push_back(std::move(owned));
    Formulation formulation(&info, std::move(rows), std::move(handlers));

    if (step_solver_ == nullptr) {
      hessian_model_ = MakeHessianModel(config_, *outer.evaluator);
      step_solver_ = MakeKktStepSolver(config_, *outer.evaluator);
      applier_ = MakeLinearStep();
      const auto* search = std::get_if<LineSearch>(&config_.mechanism);
      mechanism_ = MakeLineSearch(search != nullptr ? *search : LineSearch{});
      const auto* filter = std::get_if<Filter>(&config_.acceptance);
      acceptance_ = MakeFilter(filter != nullptr ? *filter : Filter{});
    }
    ElasticReset reset(handler);

    SolverState inner = outer;  // Shares the first group of pointers.
    inner.formulation = &formulation;
    inner.hessian_model = hessian_model_.get();
    inner.step_solver = step_solver_.get();
    inner.applier = applier_.get();
    inner.mechanism = mechanism_.get();
    inner.acceptance = acceptance_.get();
    inner.relaxation = &reset;
    inner.in_restoration = true;
    inner.start_relaxation = false;
    Start(*handler, outer_mu, &inner);

    const int first = inner.stats->iterations;
    bool converged = false;
    bool too_long = false;
    const LoopStatus status = RunLoop(inner, [&](SolverState& state) {
      if (state.stats->iterations == first) return false;
      if (MayReturn(soft_rows, outer, state)) return true;
      converged =
          handler->Converged(state.lagrangian_gradient, state.current.values,
                             state.current.iterate);
      too_long = state.stats->iterations - first >= options_.max_iterations;
      return converged || too_long;
    });
    outer.stop = inner.stop;
    outer.step_length = inner.step_length;
    if (status == LoopStatus::kStopped) {
      return RelaxationStatus::kOutOfBudget;
    }
    if (status == LoopStatus::kDone && !converged && !too_long) {
      Return(*handler, outer_mu, outer);
      return RelaxationStatus::kReturned;
    }
    const bool stuck =
        converged || IsInfeasibleStationary(
                         info, inner.current, outer.evaluator->derivatives(),
                         inner.residuals, config_.tolerances);
    if (stuck && inner.residuals.primal > config_.tolerances.primal) {
      *minimum = {.point = std::move(inner.current),
                  .gradient = std::move(inner.lagrangian_gradient),
                  .residuals = inner.residuals};
    }
    return RelaxationStatus::kFailed;
  }

  // Restoration's own treatments.
  static std::vector<RowTreatment> HardRows(const SolverState& outer,
                                            bool relax_all) {
    const ProblemInfo& info = outer.evaluator->info();
    std::vector<RowTreatment> rows = outer.formulation->treatments();
    for (Index i = 0; i < info.num_rows; ++i) {
      RowTreatment& row = rows[i];
      if (!IsHard(row)) {
        row = {.method = RowMethod::kFree};
        continue;
      }
      if (info.role(i) == RowRole::kInitialState) continue;
      if (!relax_all && info.role(i) == RowRole::kDynamics) continue;
      row.elastic = true;
      row.weight = kViolationWeight;
    }
    return rows;
  }

  // The treatments of the original method for all other rows.
  static std::vector<RowTreatment> SoftRows(const SolverState& outer) {
    std::vector<RowTreatment> rows = outer.formulation->treatments();
    for (RowTreatment& row : rows) {
      if (IsHard(row)) row = {.method = RowMethod::kFree};
    }
    return rows;
  }

  // The original variables, no lambda, and elastics that satisfy the rows.
  void Start(RestorationHandler& handler, double outer_mu, SolverState* inner) {
    Point& at = inner->current;
    Iterate& it = at.iterate;
    double violation = 0.0;
    for (Index i = 0; i < it.lambda.size(); ++i) {
      if (inner->formulation->treatments()[i].elastic) {
        violation =
            std::max(violation, std::abs(at.values.rows[i] - it.slack[i]));
      }
    }
    handler.set_mu(std::max(outer_mu, violation));
    it.lambda.setZero();
    for (Eigen::VectorXd* z :
         {&it.slack_z_lower, &it.slack_z_upper, &it.z_lower, &it.z_upper}) {
      *z = z->cwiseMin(kViolationWeight);
    }
    handler.StepAccepted(at.values, &it);
    handler.SetElastics(at.values, &it);
    inner->formulation->UpdateSlacks(at.values, &it);
    at.measures = inner->formulation->Measure(it, at.values);
    hessian_model_->Reset();
    step_solver_->Reset();
    mechanism_->Reset();
    acceptance_->Reset(at.measures);
  }

  // Whether the original method can go on from restoration's point. Leaves the
  // point in outer.trial. Hard rows keep the slacks that restoration found, and
  // soft rows start again from x.
  bool MayReturn(BarrierHandler& soft_rows, SolverState& outer,
                 const SolverState& inner) const {
    Point& trial = outer.trial;
    const Iterate& found = inner.current.iterate;
    trial.iterate = outer.current.iterate;
    trial.iterate.x = found.x;
    trial.values = inner.current.values;
    const auto& rows = outer.formulation->treatments();
    for (size_t i = 0; i < rows.size(); ++i) {
      if (IsHard(rows[i])) trial.iterate.slack[i] = found.slack[i];
    }
    soft_rows.Initialize(&outer.parameters, trial.values, &trial.iterate);
    // The point may lie on a bound that restoration moved for itself.
    outer.formulation->StepAccepted(trial.values, &trial.iterate);
    outer.formulation->UpdateSlacks(trial.values, &trial.iterate);
    trial.measures = outer.formulation->Measure(trial.iterate, trial.values);
    return trial.measures.infeasibility <=
               options_.required_reduction *
                   outer.current.measures.infeasibility &&
           outer.acceptance->AcceptsAfterRestoration(outer.current.measures,
                                                     trial.measures);
  }

  // Finds multipliers for the point in outer.trial.
  static void Return(RestorationHandler& handler, double outer_mu,
                     SolverState& outer) {
    handler.set_mu(outer_mu);
    handler.MoveMultipliers(outer.current.iterate, &outer.trial.iterate);
    // This one works on the current point, where the derivatives are.
    std::swap(outer.current, outer.trial);
    EstimateMultipliers(outer);
    std::swap(outer.current, outer.trial);
  }

  Restoration options_;
  SolverConfig config_;
  std::unique_ptr<HessianModel> hessian_model_;
  std::unique_ptr<StepSolver> step_solver_;
  std::unique_ptr<StepApplier> applier_;
  std::unique_ptr<StepMechanism> mechanism_;
  std::unique_ptr<StepAcceptance> acceptance_;
};

}  // namespace

std::unique_ptr<RelaxationMethod> MakeBarrierRestoration(
    const Restoration& options, const SolverConfig& config) {
  return std::make_unique<BarrierRestoration>(options, config);
}

}  // namespace slop
