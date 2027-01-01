#include "slop/solver/strategies.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <utility>
#include <variant>

#include "slop/solver/convergence.h"

namespace slop {
namespace {

// Updates of the inner problem without a step in between. Handlers should stop
// on their own long before this.
constexpr int kMaxUpdates = 20;

// Fills state.lagrangian_gradient. With box controls, also finds the
// multipliers of controls at their bounds from it, since shortened steps and
// multiplier updates leave them out of date. Where the sign does not fit the
// bound, the multiplier is zero and the gradient keeps the entry, so that the
// residuals show it.
void Gradient(SolverState& state) {
  auto& it = state.current.iterate;
  auto& g = state.lagrangian_gradient;
  state.formulation->LagrangianGradient(it, state.evaluator->derivatives(), g);
  if (!UsesBoxControls(*state.config)) return;
  const auto& info = state.evaluator->info();
  for (const auto& s : info.ocp->stages) {
    for (Index j = s.u; j < s.u + s.nu; ++j) {
      const double u = it.x[info.point_of_step[j]];
      const double raw = g[j] + it.z_lower[j] - it.z_upper[j];
      it.z_lower[j] = u <= info.lower[j] ? std::max(0., raw) : 0.;
      it.z_upper[j] = u >= info.upper[j] ? std::max(0., -raw) : 0.;
      g[j] = raw - it.z_lower[j] + it.z_upper[j];
    }
  }
}

// The first part of an iteration: what `done` and observers look at.
void Inspect(SolverState& state) {
  const Point& at = state.current;
  Gradient(state);
  state.residuals =
      ComputeResiduals(state.evaluator->info(), at, state.lagrangian_gradient);
}

// Factorizations so far, those inside QP solvers included.
int CountFactorizations(const SolverState& state) {
  return state.stats->qp_iterations + state.stats->factorizations +
         (state.kkt_solver == nullptr ? 0
                                      : state.kkt_solver->num_factorizations());
}

Action ReportIteration(SolverState& state) {
  if (!state.observers->wants(Interest::kIterations)) return Action::kContinue;
  const ProblemInfo& info = state.evaluator->info();
  Trajectory& parameters = state.parameters;
  parameters.barrier = 0.0;
  parameters.penalties.setZero();
  state.formulation->SaveParameters(&parameters);
  double rho = 0.0;
  for (Index i = 0; i < info.num_rows; ++i) {
    rho = std::max(rho, parameters.penalties[info.row_group[i]] *
                            info.row_scale[i] * info.row_scale[i]);
  }
  state.evaluator->MoveTo(state.current.iterate.x);
  IterationView view;
  view.iteration = state.stats->iterations;
  view.in_restoration = state.in_restoration;
  view.objective = UserObjective(info, state.current.values);
  view.residuals = state.residuals;
  view.step_length = state.step_length;
  if (state.trials > 0) {
    view.step_size = state.step.dx.lpNorm<Eigen::Infinity>();
    view.regularization = state.step.shift;
  }
  view.trials = state.trials;
  view.mu = parameters.barrier / info.objective_scale;
  view.rho = rho / info.objective_scale;
  view.nu = state.acceptance->nu();
  view.radius = state.radius;
  view.damping = state.damping;
  view.evaluations = state.evaluator->counts();
  if (state.kkt_solver != nullptr) {
    view.factorizations = state.stats->factorizations +
                          state.kkt_solver->num_factorizations() -
                          state.first_factorization;
  }
  view.qp_iterations = state.stats->qp_iterations;
  view.seconds = std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - state.start)
                     .count();
  view.x = &state.current.iterate.x;
  view.nlp = state.evaluator->nlp();
  view.ocp = state.evaluator->ocp_problem();
  return state.observers->OnIteration(view);
}

}  // namespace

double UserObjective(const ProblemInfo& info, const Values& values) {
  double objective = values.objective / info.objective_scale;
  for (Index i = 0; i < info.num_rows; ++i) {
    const std::optional<Penalty>& soft = info.soft(i);
    if (!soft.has_value()) continue;
    const double violation = std::max({0.0, info.row_lower[i] - values.rows[i],
                                       values.rows[i] - info.row_upper[i]}) /
                             info.row_scale[i];
    if (const auto* l1 = std::get_if<L1Penalty>(&*soft)) {
      objective += l1->weight * violation;
    } else {
      objective +=
          0.5 * std::get<L2Penalty>(*soft).weight * violation * violation;
    }
  }
  return objective;
}

void SolverState::Resize() {
  const ProblemInfo& info = evaluator->info();
  for (Point* point : {&current, &trial}) {
    point->iterate.Resize(info);
    point->values.rows.setZero(info.num_rows);
  }
  step.Resize(info);
  lagrangian_gradient.setZero(info.num_steps);
  parameters.penalties.setZero(static_cast<Index>(info.groups.size()));
}

bool EvaluateTrial(SolverState& state, const Step& step, double primal,
                   double dual) {
  ++state.trials;
  Point& trial = state.trial;
  trial.measures = {.objective = kInfinity, .infeasibility = kInfinity};
  if (!state.applier->Apply(state.current, step, primal, dual, *state.evaluator,
                            &trial.iterate) ||
      !state.evaluator->EvaluateValues(trial.iterate.x, &trial.values)) {
    return false;
  }
  state.formulation->UpdateSlacks(trial.values, &trial.iterate);
  trial.measures = state.formulation->Measure(trial.iterate, trial.values);
  // Rounding can put a barrier variable on its bound.
  return std::isfinite(trial.measures.objective);
}

bool EvaluateTrialDerivatives(SolverState& state) {
  state.hessian_model->BeforeMove(state);
  if (state.evaluator->EvaluateDerivatives(state.trial.iterate.x)) return true;
  // Restores the derivatives of the current point, which were defined before.
  (void)state.evaluator->EvaluateDerivatives(state.current.iterate.x);
  return false;
}

void ReportTrial(SolverState& state, const Verdict& verdict, double step_length,
                 bool is_correction) {
  if (!verdict.accepted) ++state.stats->rejected_steps;
  if (!state.observers->wants(Interest::kTrials)) return;
  state.observers->OnTrial({.iteration = state.stats->iterations,
                            .is_correction = is_correction,
                            .step_length = step_length,
                            .objective = state.trial.measures.objective,
                            .infeasibility = state.trial.measures.infeasibility,
                            .accepted = verdict.accepted,
                            .reason = verdict.reason});
}

LoopStatus RunLoop(SolverState& state,
                   const std::function<bool(SolverState&)>& done) {
  using Clock = std::chrono::steady_clock;
  const auto stop = [&state](SolveStatus status) {
    state.stop = status;
    return LoopStatus::kStopped;
  };
  Clock::time_point began = Clock::now();
  Clock::duration needed{0};
  int factorizations = CountFactorizations(state);
  while (true) {
    Inspect(state);
    if (ReportIteration(state) == Action::kStop) {
      return stop(SolveStatus::kStopped);
    }
    if (done(state)) return LoopStatus::kDone;
    if (state.stats->iterations >= state.config->max_iterations) {
      return stop(SolveStatus::kMaxIterations);
    }
    // Step solvers and relaxations watch the time between factorizations, so
    // there only has to be enough for one, with its share of the rest. The last
    // iteration tells how long that takes.
    if (state.deadline != Clock::time_point::max() &&
        Clock::now() + needed >= state.deadline) {
      return stop(SolveStatus::kTimeLimit);
    }

    Point& current = state.current;
    for (int k = 0; k < kMaxUpdates &&
                    state.formulation->Update(state.lagrangian_gradient,
                                              current.values, &current.iterate);
         ++k) {
      ++state.stats->outer_iterations;
      ++state.inner_problem;
      state.formulation->UpdateSlacks(current.values, &current.iterate);
      current.measures =
          state.formulation->Measure(current.iterate, current.values);
      state.acceptance->Reset(current.measures);
      Inspect(state);
    }

    state.trials = 0;
    state.step_length = 0.0;
    bool relaxed = false;
    AdvanceStatus advance = AdvanceStatus::kFailed;
    // If the violation has stalled, the relaxation runs first. If it fails, the
    // method goes on with an ordinary step.
    RelaxationStatus relaxation = RelaxationStatus::kFailed;
    if (std::exchange(state.start_relaxation, false)) {
      relaxation = state.relaxation->Run(state);
      if (relaxation == RelaxationStatus::kFailed &&
          !state.evaluator->EvaluateDerivatives(current.iterate.x)) {
        return LoopStatus::kFailed;
      }
    }
    if (relaxation == RelaxationStatus::kFailed) {
      if (state.step_solver->Prepare(state) == StepStatus::kOk) {
        advance = state.mechanism->Advance(state);
      }
    }
    // Step solvers give up when time runs out.
    if (relaxation == RelaxationStatus::kFailed &&
        advance != AdvanceStatus::kAccepted &&
        std::chrono::steady_clock::now() >= state.deadline) {
      return stop(SolveStatus::kTimeLimit);
    }
    // A relaxation reduces the violation, so it cannot help at a feasible
    // point.
    if (relaxation == RelaxationStatus::kFailed &&
        advance == AdvanceStatus::kFailed &&
        !(state.residuals.primal > state.config->tolerances.primal)) {
      return LoopStatus::kFailed;
    }
    if (advance != AdvanceStatus::kAccepted) {
      if (relaxation == RelaxationStatus::kFailed) {
        if (state.relaxation == nullptr) return LoopStatus::kFailed;
        relaxation = state.relaxation->Run(state);
      }
      switch (relaxation) {
        case RelaxationStatus::kReturned:
          relaxed = true;
          break;
        case RelaxationStatus::kLocallyInfeasible:
          return LoopStatus::kLocallyInfeasible;
        case RelaxationStatus::kOutOfBudget:
          return LoopStatus::kStopped;
        case RelaxationStatus::kFailed:
          return LoopStatus::kFailed;
      }
    }

    Point& next = state.trial;
    state.formulation->StepAccepted(next.values, &next.iterate);
    next.measures = state.formulation->Measure(next.iterate, next.values);
    state.evaluator->StepAccepted(next.iterate.x);
    std::swap(state.current, state.trial);
    // A relaxation can move far, which tells nothing about the local curvature
    // or a good step length.
    if (relaxed) {
      state.hessian_model->Reset();
      state.mechanism->Reset();
    } else {
      state.hessian_model->AfterMove(state);
    }
    state.step_factorization =
        relaxed || state.step.kkt_solver == nullptr
            ? -1
            : state.step.kkt_solver->num_factorizations();
    const Clock::time_point now = Clock::now();
    const int count = CountFactorizations(state);
    needed = (now - std::exchange(began, now)) /
             std::max(1, count - std::exchange(factorizations, count));
    ++state.stats->iterations;
    if (state.in_restoration) ++state.stats->restoration_iterations;
  }
}

}  // namespace slop
