#include "slop/solver/solver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "slop/algorithms/augmented_lagrangian/augmented_lagrangian.h"
#include "slop/algorithms/ddp/ddp.h"
#include "slop/algorithms/globalization/filter.h"
#include "slop/algorithms/interior_point/interior_point.h"
#include "slop/algorithms/sqp/sqp.h"
#include "slop/core/thread_pool.h"
#include "slop/linalg/backends.h"
#include "slop/riccati/riccati.h"
#include "slop/solver/check_config.h"
#include "slop/solver/convergence.h"
#include "slop/solver/infeasibility.h"
#include "slop/solver/newton.h"
#include "slop/solver/scaling.h"

namespace slop {
namespace {

using Clock = std::chrono::steady_clock;

// Iterations in a row at acceptable points, without progress, before the best
// of them is good enough.
constexpr int kStallIterations = 15;
// An objective this low, at a feasible point, will not stop falling.
constexpr double kUnboundedObjective = -1e20;

bool IsWarm(const Trajectory& guess) {
  return guess.lambda.size() > 0 || guess.z.size() > 0 || guess.barrier > 0.0;
}

bool PenalizesBounds(const SolverConfig& config, const ProblemInfo& info) {
  if (!IsAugmentedLagrangian(config.inequalities)) return false;
  for (Index j = 0; j < info.num_steps; ++j) {
    if (info.has_lower(j) || info.has_upper(j)) return true;
  }
  return false;
}

// Whether every variable that is not fixed lies strictly inside its bounds.
bool IsInside(const ProblemInfo& info, const Eigen::VectorXd& x) {
  for (Index j = 0; j < info.num_steps; ++j) {
    const Index p = info.point_of_step[j];
    if (p < 0 || info.fixed[j]) continue;
    if (!(x[p] > info.lower[j] && x[p] < info.upper[j])) return false;
  }
  return true;
}

// The solver of linear systems, or null if the method has none.
absl::StatusOr<std::unique_ptr<KktSolver>> MakeKktSolver(
    const SolverConfig& config, const MatrixLayout& layout, ThreadPool* pool) {
  absl::StatusOr<std::unique_ptr<KktSolver>> solver;
  if (const auto* ldl = std::get_if<Ldl>(&config.subproblem)) {
    solver = MakeLdl(ldl->backend);
  } else if (const auto* c = std::get_if<Cholesky>(&config.subproblem)) {
    solver = MakeCholesky(c->backend, pool);
  } else if (std::holds_alternative<Riccati>(config.subproblem)) {
    solver = MakeRiccati();
  } else {
    // QP and LP methods solve linear systems for the equality step, and to
    // test whether the Hessian is positive definite.
    const auto* qp = std::get_if<QpSolver>(&config.subproblem);
    const auto* lp = std::get_if<LpSolver>(&config.subproblem);
    if (!(qp != nullptr && qp->equality_step) &&
        !(lp != nullptr && lp->equality_step) &&
        std::holds_alternative<NoConvexification>(config.convexification)) {
      return nullptr;
    }
    if (std::holds_alternative<OcpLayout>(layout)) {
      solver = MakeRiccati();
    } else {
      solver = MakeLdl(std::holds_alternative<DenseLayout>(layout)
                           ? LdlBackend::kDense
                           : LdlBackend::kMumps);
    }
  }
  if (solver.ok() && std::holds_alternative<LBfgs>(config.curvature)) {
    return WithLowRank(*std::move(solver));
  }
  return solver;
}

}  // namespace

struct Solver::Impl {
  explicit Impl(int threads)
      : pool(threads > 1 ? std::make_unique<ThreadPool>(threads) : nullptr) {}

  // `Problem` is an OcpProblem or a pointer to an Nlp.
  template <typename Problem>
  absl::Status Create(Problem problem, const SolverConfig& given);
  // Builds everything that depends on the config and the evaluator's info().
  // Keeps the linear solver if there is one, since it only depends on sizes and
  // patterns.
  absl::Status SetUp();
  // After stages were exchanged. Sets `*rebuilt` if it replaced the evaluator,
  // and with it the memory of the problem. After an error, the solver is
  // unusable if so, and otherwise as it was.
  absl::Status ProblemChanged(bool* rebuilt);
  void Solve(const Trajectory& guess, SolveResult* result);

  // Each step of a solve returns false if it cannot go on.
  bool ReadProblem();
  void ReportStart();
  bool CheckGuess(const Trajectory& guess);
  bool Start(const Trajectory& guess);
  void Scale();
  bool Done(SolverState& state);
  SolveStatus Finish(LoopStatus status);
  bool GoToBest();
  bool RestartFromGuess();
  Index FindViolatedFreeRow() const;
  void BuildFormulation();
  std::string ExplainFailure();
  bool HaveGains(SolveStatus status);
  void Export(SolveResult* result);
  void GiveShape(Trajectory* trajectory) const;
  bool Fail(std::string message) {
    failure = std::move(message);
    return false;
  }

  SolverConfig config;  // Resolved.
  TimeLedger ledger;
  std::unique_ptr<ThreadPool> pool;  // Null with one thread.
  std::unique_ptr<Evaluator> evaluator;
  std::unique_ptr<KktSolver> kkt_solver;
  bool is_set_up = false;  // Whether what follows fits the problem.
  std::unique_ptr<Formulation> formulation;
  ScaleFactors factors;
  ScaleFactors next_factors;  // Scratch space of Scale.
  std::unique_ptr<HessianModel> hessian_model;
  std::unique_ptr<StepSolver> step_solver;
  std::unique_ptr<StepApplier> applier;
  std::unique_ptr<StepMechanism> mechanism;
  std::unique_ptr<StepAcceptance> acceptance;
  std::unique_ptr<RelaxationMethod> relaxation;
  ObserverList observers;

  SolverState state;
  InfeasibilityTest infeasibility{&state};
  SolveStats stats;
  std::optional<SolveStatus> verdict;  // Why Done() ended the loop.

  // Progress of a solve.
  double least_error = kInfinity;
  double least_dual = kInfinity;  // Since least_error fell.
  int stalled = 0;
  double least_violation = kInfinity;
  int violation_stalled = 0;
  Point best;  // The most accurate acceptable point, if any.
  double best_error = kInfinity;
  Eigen::VectorXd first_x;     // Where the solve started.
  Eigen::VectorXd prepared_x;  // Before StepApplier::PreparePoint.
  Trajectory warm;             // Only mu and rho of the guess, scaled.
  bool restarted = false;
  bool has_feasible_point = false;   // The restart found one.
  std::string failure;               // Why the solve did not start, if known.
  bool start_is_infeasible = false;  // That is why.
  Eigen::VectorXd state_offset;      // For Feedback.
};

template <typename Problem>
absl::Status Solver::Impl::Create(Problem problem, const SolverConfig& given) {
  absl::StatusOr<std::unique_ptr<Evaluator>> made = MakeEvaluator(
      std::move(problem), {.pool = pool.get(),
                           .ledger = &ledger,
                           .fix_later_states = !PenalizesFixedStates(given)});
  if (!made.ok()) return made.status();
  evaluator = *std::move(made);
  const OcpProblem* ocp = evaluator->ocp_problem();
  const ProblemTraits traits =
      ocp != nullptr ? GetTraits(*ocp) : GetTraits(*evaluator->nlp());
  const absl::Status status = ToStatus(CheckConfig(traits, given));
  if (!status.ok()) return status;
  config = ResolveAuto(traits, given);
  return SetUp();
}

absl::Status Solver::Impl::SetUp() {
  const ProblemInfo& info = evaluator->info();
  is_set_up = false;
  if (kkt_solver == nullptr) {
    absl::StatusOr<std::unique_ptr<KktSolver>> kkt =
        MakeKktSolver(config, info.layout, pool.get());
    if (!kkt.ok()) return kkt.status();
    kkt_solver = *std::move(kkt);
    if (kkt_solver != nullptr) {
      KktSystem system;
      system.hessian = &evaluator->hessian();
      system.jacobian = &evaluator->derivatives().jacobian;
      system.Reset();
      const absl::Status status = kkt_solver->Analyze(system);
      if (!status.ok()) return status;
    }
  }

  hessian_model = MakeHessianModel(config, *evaluator);
  if (IsQpOrLp(config.subproblem)) {
    absl::StatusOr<std::unique_ptr<StepSolver>> qp =
        MakeQpStepSolver(config, *evaluator);
    if (!qp.ok()) return qp.status();
    step_solver = *std::move(qp);
  } else {
    step_solver = MakeKktStepSolver(config, *evaluator);
  }

  if (const auto* rollout = std::get_if<NonlinearRollout>(&config.step)) {
    applier = MakeRollout(*rollout);
  } else {
    applier = MakeLinearStep();
  }

  if (const auto* search = std::get_if<LineSearch>(&config.mechanism)) {
    mechanism = MakeLineSearch(*search);
  } else if (const auto* trust = std::get_if<TrustRegion>(&config.mechanism)) {
    mechanism = MakeTrustRegion(*trust);
  } else {
    mechanism =
        MakeLevenbergMarquardt(std::get<LevenbergMarquardt>(config.mechanism));
  }

  if (const auto* merit = std::get_if<MeritFunction>(&config.acceptance)) {
    acceptance = MakeMeritFunction(*merit);
  } else if (const auto* filter = std::get_if<Filter>(&config.acceptance)) {
    acceptance = MakeFilter(*filter);
  } else {
    acceptance = MakeFunnel(std::get<Funnel>(config.acceptance));
  }

  if (const auto* restore = std::get_if<Restoration>(&config.relaxation)) {
    relaxation = IsQpOrLp(config.subproblem)
                     ? MakeQpRestoration(*restore, config)
                     : MakeBarrierRestoration(*restore, config);
  } else if (const auto* elastic = std::get_if<Elastic>(&config.relaxation)) {
    relaxation = MakeElastic(*elastic, config);
  }

  NoScaleFactors(info, &factors);
  state.config = &config;
  state.evaluator = evaluator.get();
  state.kkt_solver = kkt_solver.get();
  state.stats = &stats;
  state.observers = &observers;
  state.ledger = &ledger;
  state.hessian_model = hessian_model.get();
  state.step_solver = step_solver.get();
  state.applier = applier.get();
  state.mechanism = mechanism.get();
  state.acceptance = acceptance.get();
  state.relaxation = relaxation.get();
  state.Resize();
  best = state.current;
  BuildFormulation();
  is_set_up = true;
  return absl::OkStatus();
}

absl::Status Solver::Impl::ProblemChanged(bool* rebuilt) {
  *rebuilt = false;
  OcpProblem* problem = evaluator->ocp_problem();
  absl::Status status = ToStatus(CheckConfig(*problem, config));
  if (!status.ok()) return status;
  absl::StatusOr<std::unique_ptr<Evaluator>> next = MakeEvaluator(
      problem, {.pool = pool.get(),
                .ledger = &ledger,
                .fix_later_states = !PenalizesFixedStates(config)});
  if (!next.ok()) return next.status();
  if (evaluator->TakeProblem(next->get())) return absl::OkStatus();
  // Everything else refers to the evaluator or was built for its sizes.
  *rebuilt = true;
  acceptance.reset();
  mechanism.reset();
  applier.reset();
  relaxation.reset();
  step_solver.reset();
  hessian_model.reset();
  formulation.reset();
  kkt_solver.reset();
  evaluator = *std::move(next);
  state = SolverState();
  return SetUp();
}

void Solver::Impl::BuildFormulation() {
  const ProblemInfo& info = evaluator->info();
  std::vector<RowTreatment> treatments = AssignTreatments(info, config);
  std::vector<std::unique_ptr<ConstraintHandler>> handlers;
  // The barrier comes first: an augmented Lagrangian on the same row needs the
  // slack's step.
  if (const auto* barrier = std::get_if<Barrier>(&config.inequalities)) {
    handlers.push_back(
        MakeBarrierHandler(*barrier, config.tolerances, info, treatments));
  }
  bool penalty = PenalizesBounds(config, info);
  if (UsesBoxControls(config)) {
    penalty = false;
    for (const auto& s : info.ocp->stages)
      for (Index j = s.x; j < s.u; ++j)
        penalty |= info.has_lower(j) || info.has_upper(j);
  }
  for (const RowTreatment& row : treatments) {
    penalty |= row.method == RowMethod::kAugmentedLagrangian;
  }
  if (penalty) {
    handlers.push_back(
        MakeAugmentedLagrangianHandler(config, info, treatments));
  }
  std::erase(handlers, nullptr);
  formulation = std::make_unique<Formulation>(&info, std::move(treatments),
                                              std::move(handlers));
  state.formulation = formulation.get();
}

// Sets the scaling of a solve, and fits the formulation to it.
void Solver::Impl::Scale() {
  const ProblemInfo& info = evaluator->info();
  ScaleFactors& next = next_factors;
  NoScaleFactors(info, &next);
  if (const auto* user = std::get_if<UserScaling>(&config.scaling)) {
    UserScaleFactors(*user, info, &next);
  } else if (const auto* automatic =
                 std::get_if<GradientScaling>(&config.scaling)) {
    evaluator->SetScaling(next.objective, next.groups);
    // An undefined start fails later, with a better explanation.
    if (evaluator->EvaluateDerivatives(state.current.iterate.x)) {
      GradientScaleFactors(*automatic, info, evaluator->derivatives(), &next);
    }
  }
  evaluator->SetScaling(next.objective, next.groups);
  evaluator->SetStepSizes(next.steps);
  factors = next;
  formulation->ScalingChanged(config);
}

// Reads what may have changed since the last solve, and sets the method up
// again if it has to.
bool Solver::Impl::ReadProblem() {
  if (std::string change = evaluator->FindChange(); !change.empty()) {
    return Fail(std::move(change));
  }
  evaluator->StartSolve();
  if (Evaluator::BoundsMistake bounds = evaluator->CheckBounds();
      !bounds.message.empty()) {
    start_is_infeasible = bounds.infeasible;
    return Fail(std::move(bounds.message));
  }
  if (evaluator->UpdateBoundKinds()) is_set_up = false;
  if (is_set_up) return true;
  const OcpProblem* ocp = evaluator->ocp_problem();
  absl::Status status =
      ToStatus(ocp != nullptr ? CheckConfig(*ocp, config)
                              : CheckConfig(*evaluator->nlp(), config));
  if (status.ok()) status = SetUp();
  return status.ok() || Fail(std::string(status.message()));
}

bool Solver::Impl::CheckGuess(const Trajectory& guess) {
  const ProblemInfo& info = evaluator->info();
  if (guess.x.size() != info.num_points) {
    return Fail(absl::StrCat("the guess has size ", guess.x.size(),
                             ", but there are ", info.num_points,
                             " variables"));
  }
  const auto fits = [](const Eigen::VectorXd& v, Index size) {
    return v.size() == 0 || v.size() == size;
  };
  if (!fits(guess.lambda, info.num_rows) || !fits(guess.z, info.num_steps)) {
    return Fail("the guess has multipliers of the wrong size");
  }
  if (!guess.x.allFinite() || !guess.lambda.allFinite() ||
      !guess.z.allFinite()) {
    return Fail("the guess is not finite");
  }
  // Where a quaternion is zero, every gradient is too. Small errors vanish with
  // the first step.
  constexpr double kOffManifold = 1e-3;
  state.step.dx.setZero(info.num_steps);
  Eigen::VectorXd& same = state.trial.iterate.x;
  evaluator->Integrate(guess.x, state.step.dx, same);
  if (!((same - guess.x).lpNorm<Eigen::Infinity>() <= kOffManifold)) {
    return Fail(
        "the guess is not a point of the manifold; quaternions must have "
        "length 1");
  }
  return true;
}

bool Solver::Impl::Start(const Trajectory& guess) {
  const ProblemInfo& info = evaluator->info();
  Iterate& it = state.current.iterate;
  it.Resize(info);
  it.x = guess.x;
  for (Index j = 0; j < info.num_steps; ++j) {
    if (info.fixed[j]) it.x[info.point_of_step[j]] = info.lower[j];
  }
  if (UsesBoxControls(config)) {
    for (const auto& s : info.ocp->stages) {
      for (Index j = s.u; j < s.u + s.nu; ++j) {
        double& u = it.x[info.point_of_step[j]];
        u = std::clamp(u, info.lower[j], info.upper[j]);
      }
    }
  }
  // A restart keeps the scaling, and with it what is known about other points.
  if (!restarted) Scale();

  // Multipliers of the scaled problem.
  const double f_scale = info.objective_scale;
  if (guess.lambda.size() > 0) {
    it.lambda = f_scale * guess.lambda.cwiseQuotient(info.row_scale);
  }
  if (guess.z.size() > 0) {
    for (Index j = 0; j < info.num_steps; ++j) {
      if (info.fixed[j]) continue;
      if (info.has_upper(j))
        it.z_upper[j] = f_scale * std::max(0.0, guess.z[j]);
      if (info.has_lower(j)) {
        it.z_lower[j] = f_scale * std::max(0.0, -guess.z[j]);
      }
    }
  }
  warm.barrier = guess.barrier * f_scale;
  if (guess.penalties.size() == factors.groups.size()) {
    warm.penalties =
        guess.penalties.array() * f_scale / factors.groups.array().square();
  } else {
    warm.penalties.setZero(factors.groups.size());
  }
  const bool is_warm = IsWarm(guess);

  formulation->PreparePoint(is_warm ? &warm : nullptr, &it);
  prepared_x = it.x;
  applier->PreparePoint(*evaluator, &it);
  // A rollout can leave the bounds, where a barrier is undefined, or grow until
  // the cost overflows. Then the solve starts from the point before it, and
  // later steps close the gaps in the dynamics.
  const auto evaluate = [&] {
    return evaluator->EvaluateValues(it.x, &state.current.values) &&
           evaluator->EvaluateDerivatives(it.x);
  };
  const bool is_inside =
      !std::holds_alternative<Barrier>(config.inequalities) ||
      IsInside(info, it.x);
  if (!is_inside || !evaluate()) {
    it.x = prepared_x;
    if (!evaluate()) return false;
  }
  if (!restarted) first_x = it.x;
  if (const Index i = FindViolatedFreeRow(); i >= 0) {
    start_is_infeasible = true;
    return Fail(absl::StrCat(RowName(info, i), " is ",
                             state.current.values.rows[i] / info.row_scale[i],
                             ", out of its bounds, and depends only on "
                             "variables that equal bounds hold"));
  }
  formulation->Initialize(is_warm ? &warm : nullptr, state.current.values, &it);
  formulation->ChooseParameters(is_warm ? &warm : nullptr, state.current.values,
                                evaluator->derivatives(), &it);
  if (guess.lambda.size() == 0 && kkt_solver != nullptr) {
    EstimateMultipliers(state);
  }
  state.current.measures = formulation->Measure(it, state.current.values);
  hessian_model->Reset();
  step_solver->Reset();
  mechanism->Reset();
  acceptance->Reset(state.current.measures);
  return true;
}

// A hard row that no step can change, violated by more than any result may be.
// Or -1 if there is none.
Index Solver::Impl::FindViolatedFreeRow() const {
  const ProblemInfo& info = evaluator->info();
  const double tolerance =
      config.tolerances.acceptable_factor * config.tolerances.primal;
  for (Index i = 0; i < info.num_rows; ++i) {
    if (info.row_type[i] != RowType::kFree || info.soft(i).has_value()) {
      continue;
    }
    const double room = tolerance * info.row_scale[i];
    const double c = state.current.values.rows[i];
    if (c < info.row_lower[i] - room || c > info.row_upper[i] + room) return i;
  }
  return -1;
}

bool Solver::Impl::Done(SolverState& s) {
  const double error = RelativeError(s.residuals, config.tolerances);
  if (error <= 1.0) {
    verdict = SolveStatus::kConverged;
    return true;
  }
  // Soft penalties only add to it, so they need a look only if this is low.
  const ProblemInfo& info = evaluator->info();
  const Values& values = s.current.values;
  if (values.objective / info.objective_scale < kUnboundedObjective &&
      s.residuals.primal <= config.tolerances.primal &&
      UserObjective(info, values) < kUnboundedObjective) {
    verdict = SolveStatus::kUnbounded;
    return true;
  }
  if (error <= config.tolerances.acceptable_factor && error < best_error) {
    best = s.current;
    best_error = error;
  }
  // At a minimum of the violation, a line search can accept ever shorter steps
  // without end. So once the violation stalls, this tests for a minimum, which
  // either ends the solve or starts the relaxation.
  if (s.residuals.primal < kStallReduction * least_violation) {
    least_violation = s.residuals.primal;
    violation_stalled = 0;
  } else if (s.residuals.primal > config.tolerances.primal &&
             ++violation_stalled >= kStallIterations) {
    violation_stalled = 0;
    if (has_feasible_point) return false;
    if (s.relaxation != nullptr) {
      s.start_relaxation =
          infeasibility.Show(InfeasibilityTest::Look::kWithoutMoving);
    } else if (infeasibility.Show(InfeasibilityTest::Look::kStalled)) {
      if (RestartFromGuess()) return false;
      verdict = SolveStatus::kLocallyInfeasible;
      return true;
    }
  }
  // Far from a solution, errors may rise for long while a method advances.
  if (error > config.tolerances.acceptable_factor) {
    stalled = 0;
  } else if (error < kStallReduction * least_error) {
    least_error = error;
    least_dual = s.residuals.dual;
    stalled = 0;
  } else if (s.residuals.dual < kStallReduction * least_dual) {
    // An inner solve cannot reduce a violation that belongs to its multiplier
    // estimates, which hides that it advances.
    least_dual = s.residuals.dual;
    stalled = 0;
  } else if (++stalled >= kStallIterations) {
    verdict =
        GoToBest() ? SolveStatus::kAcceptable : SolveStatus::kNumericalFailure;
    return true;
  }
  return false;
}

// Returns to the most accurate acceptable point.
bool Solver::Impl::GoToBest() {
  std::swap(state.current, best);
  state.step_factorization = -1;  // The last step led somewhere else.
  if (!evaluator->EvaluateDerivatives(state.current.iterate.x)) return false;
  state.residuals = UpdateResiduals(state.current, &state);
  return true;
}

// The objective may have pulled the method into a corner where the constraints
// cannot be satisfied, though they can elsewhere. So before calling a problem
// infeasible, this looks for a feasible point from the guess, without the
// objective. If there is one, the solve starts again from it, once, with a
// penalty that holds it there.
bool Solver::Impl::RestartFromGuess() {
  constexpr double kShareOfMaxPenalty = 1e-4;
  if (restarted) return false;
  restarted = true;
  const ProblemInfo& info = evaluator->info();
  Point start = state.current;
  start.iterate.x = first_x;
  if (info.ocp != nullptr) {
    // The guess need not have the given initial state. The current point does.
    Eigen::VectorXd move(info.num_steps);
    evaluator->Difference(first_x, state.current.iterate.x, move);
    move.tail(info.num_steps - info.ocp->stages[0].nx).setZero();
    evaluator->Integrate(first_x, move, start.iterate.x);
  }
  bool restart = infeasibility.FindFeasiblePoint(&start);
  has_feasible_point = restart;
  if (restart) {
    Trajectory guess;
    guess.x = start.iterate.x;
    guess.lambda.setZero(info.num_rows);
    if (const double max = infeasibility.MaxPenalty(); max < kInfinity) {
      guess.penalties = kShareOfMaxPenalty * max *
                        factors.groups.array().square() / info.objective_scale;
    }
    start = state.current;
    restart = Start(guess);
    if (!restart) state.current = start;
  }
  // The search left other derivatives behind.
  (void)evaluator->EvaluateDerivatives(state.current.iterate.x);
  state.residuals = UpdateResiduals(state.current, &state);
  least_error = kInfinity;
  stalled = 0;
  least_violation = kInfinity;
  return restart;
}

SolveStatus Solver::Impl::Finish(LoopStatus status) {
  if (status == LoopStatus::kDone) return *verdict;
  // Levenberg-Marquardt knows when only roundoff is left of the gradient.
  if (state.stop == SolveStatus::kStopped ||
      state.stop == SolveStatus::kConverged) {
    return *state.stop;
  }
  if (std::isfinite(best_error) && GoToBest()) return SolveStatus::kAcceptable;
  if (status == LoopStatus::kLocallyInfeasible) {
    return SolveStatus::kLocallyInfeasible;
  }
  // The test below takes at least as long as an iteration, so it is left out
  // after the time limit. After only a few iterations it is too early to judge.
  if (state.stop == SolveStatus::kTimeLimit ||
      (state.stop == SolveStatus::kMaxIterations &&
       stats.iterations < kStallIterations)) {
    return *state.stop;
  }
  // A method without a relaxation does not know why it is stuck. A failed
  // relaxation leaves the derivatives of some other point behind.
  if ((relaxation == nullptr ||
       evaluator->EvaluateDerivatives(state.current.iterate.x)) &&
      infeasibility.Show(InfeasibilityTest::Look::kAtLast)) {
    return SolveStatus::kLocallyInfeasible;
  }
  if (status == LoopStatus::kStopped) return *state.stop;
  return SolveStatus::kNumericalFailure;
}

// Whether the multiplier of c in [lower, upper] says that c stays where it is
// when other things change a little: with equal bounds, or at a bound with a
// multiplier. Not at a soft L1 row that is violated, where the multiplier is at
// its `limit` and c is free to move. This is the test of primal-dual active set
// methods. It compares the multiplier with the distance to the bound times a
// typical curvature, which has the same units. Near a bound with a tiny
// multiplier the answer can be wrong.
bool IsHeld(double multiplier, double c, double lower, double upper,
            double curvature, double limit = kInfinity) {
  const double above = multiplier + curvature * (c - upper);
  const double below = multiplier + curvature * (c - lower);
  if (lower == upper) return std::abs(above) <= limit;
  return above > 0.0 ? above <= limit : below < 0.0 && below >= -limit;
}

// Makes the KKT solver's gains those of the current point. Usually that is so
// after the last step. But a QP step leaves no factorization, nor does a solve
// that starts at the solution, and a penalty acts like a spring: unless it is
// stiff, the gains differ from those of the constraint it stands for. All of
// them need a factorization here, in which rows and bounds either hold or do
// not count, whatever method the solve used.
bool Solver::Impl::HaveGains(SolveStatus status) {
  const ProblemInfo& info = evaluator->info();
  if (kkt_solver == nullptr ||
      !std::holds_alternative<OcpLayout>(info.layout)) {
    return false;
  }
  const auto& treatments = formulation->treatments();
  const auto is_spring = [&](const RowTreatment& row) {
    return row.method == RowMethod::kAugmentedLagrangian && !row.barrier &&
           row.fixed_penalty == 0.0;
  };
  const bool from_step =
      stats.iterations > 0 &&
      state.step_factorization == kkt_solver->num_factorizations();
  if (from_step && !PenalizesBounds(config, info) &&
      std::none_of(treatments.begin(), treatments.end(), is_spring)) {
    return true;
  }
  if (status != SolveStatus::kConverged && status != SolveStatus::kAcceptable &&
      status != SolveStatus::kMaxIterations) {
    return from_step;
  }

  const Iterate& it = state.current.iterate;
  HessianView hessian;
  if (!hessian_model->Evaluate(state, &hessian)) return false;
  KktSystem& system = state.scratch_system;
  system.hessian = hessian.matrix;
  system.low_rank = hessian.low_rank;
  system.jacobian = &evaluator->derivatives().jacobian;
  system.Reset();
  system.diagonal.setConstant(hessian.identity);
  // The mean of |H * 1|, to compare multipliers with distances.
  double curvature = hessian.identity;
  if (hessian.matrix != nullptr) {
    state.scratch_rhs.setZero(info.num_steps + info.num_rows);
    state.scratch_solution.setOnes(info.num_steps + info.num_rows);
    auto product = state.scratch_rhs.head(info.num_steps);
    hessian.matrix->MultiplyAdd(
        1.0, state.scratch_solution.head(info.num_steps), product);
    curvature += product.lpNorm<1>() / info.num_steps;
  }
  if (curvature == 0.0) curvature = 1.0;
  for (Index i = 0; i < info.num_rows; ++i) {
    const RowTreatment& row = treatments[i];
    const bool has_weight = row.method == RowMethod::kPenalized || row.elastic;
    const double limit = has_weight ? row.weight : row.multiplier_limit;
    if (row.method == RowMethod::kFree ||
        !IsHeld(it.lambda[i], state.current.values.rows[i], info.row_lower[i],
                info.row_upper[i], curvature, limit)) {
      system.kinds[i] = RowKind::kInactive;
    } else if (row.fixed_penalty > 0.0) {
      system.kinds[i] = RowKind::kRegularized;
      system.d[i] = 1.0 / row.fixed_penalty;
    }
  }
  system.pinned.assign(info.num_steps, 0);
  for (Index j = 0; j < info.num_steps; ++j) {
    const Index p = info.point_of_step[j];
    system.pinned[j] =
        p >= 0 && IsHeld(it.z_upper[j] - it.z_lower[j], it.x[p], info.lower[j],
                         info.upper[j], curvature);
  }
  const TimeLedger::Scope scope(&ledger, TimeCategory::kLinearAlgebra);
  FactorStatus factored = kkt_solver->Factor(system).status;
  if (factored == FactorStatus::kSingular) {
    system.dual_regularization = 1e-8;
    factored = kkt_solver->Factor(system).status;
  }
  return factored == FactorStatus::kOk;
}

// After kNumericalFailure: whether the user's functions are to blame, and
// which.
std::string Solver::Impl::ExplainFailure() {
  if (!state.failure.empty()) return state.failure;
  const bool exact = std::holds_alternative<ExactHessian>(config.curvature);
  std::string where = evaluator->FindUndefined(state.current.iterate.x, exact);
  if (!where.empty()) {
    return absl::StrCat(
        where, stats.iterations == 0 ? " at the guess" : " at the last point");
  }
  if (state.trials > 0) {
    where = evaluator->FindUndefined(state.trial.iterate.x, false);
    if (!where.empty()) {
      return absl::StrCat("no step was good enough; where the last one led, ",
                          where);
    }
  }
  return "no step was good enough";
}

// Lets a solution that came from a plain vector be read by stage.
void Solver::Impl::GiveShape(Trajectory* trajectory) const {
  const OcpProblem* problem = evaluator->ocp_problem();
  if (problem == nullptr || trajectory->num_stages() > 0 ||
      trajectory->x.size() != evaluator->info().num_points) {
    return;
  }
  Trajectory shaped = problem->MakeTrajectory();
  shaped.x = std::move(trajectory->x);
  shaped.lambda = std::move(trajectory->lambda);
  shaped.z = std::move(trajectory->z);
  shaped.barrier = trajectory->barrier;
  shaped.penalties = std::move(trajectory->penalties);
  *trajectory = std::move(shaped);
}

void Solver::Impl::Export(SolveResult* result) {
  const ProblemInfo& info = evaluator->info();
  const Iterate& it = state.current.iterate;
  const double f_scale = info.objective_scale;
  Trajectory& out = result->solution;
  out.x = it.x;
  out.lambda = it.lambda.cwiseProduct(info.row_scale) / f_scale;
  out.z = (it.z_upper - it.z_lower) / f_scale;
  for (Index j = 0; j < info.num_steps; ++j) {
    // The multiplier of a fixed variable is whatever makes it stationary.
    if (info.fixed[j]) out.z[j] -= state.lagrangian_gradient[j] / f_scale;
  }
  out.barrier = 0.0;
  out.penalties.setZero(factors.groups.size());
  formulation->SaveParameters(&out);
  out.barrier /= f_scale;
  out.penalties.array() *= factors.groups.array().square() / f_scale;

  result->objective = UserObjective(info, state.current.values);
  result->residuals = state.residuals;
  const FeedbackGains* gains =
      config.feedback_gains && HaveGains(result->status) ? kkt_solver->gains()
                                                         : nullptr;
  if (gains != nullptr) {
    result->gains = gains->state;
  } else {
    result->gains.clear();
  }
}

void Solver::Impl::ReportStart() {
  const ProblemInfo& info = evaluator->info();
  StartView view;
  view.nlp = evaluator->nlp();
  view.ocp = evaluator->ocp_problem();
  view.num_variables = info.num_steps;
  for (Index j = 0; j < info.num_steps; ++j) {
    view.num_bounds += info.has_lower(j) || info.has_upper(j);
  }
  for (const RowType type : info.row_type) {
    view.num_equalities += type == RowType::kEquality;
    view.num_inequalities += type == RowType::kInequality;
  }
  view.config = &config;
  observers.OnStart(view);
}

void Solver::Impl::Solve(const Trajectory& guess, SolveResult* result) {
  ledger.Start(TimeCategory::kSetup);
  stats = SolveStats();
  state.start = Clock::now();
  state.deadline = Clock::time_point::max();
  // Beyond a century, adding would overflow.
  if (config.max_seconds < 3e9) {
    state.deadline =
        state.start + std::chrono::duration_cast<Clock::duration>(
                          std::chrono::duration<double>(config.max_seconds));
  }
  state.stop.reset();
  state.failure.clear();
  state.step_factorization = -1;
  state.start_relaxation = false;
  state.trials = 0;
  state.step_length = 0.0;
  state.radius = 0.0;
  state.damping = 0.0;
  verdict.reset();
  least_error = kInfinity;
  least_dual = kInfinity;
  best_error = kInfinity;
  stalled = 0;
  least_violation = kInfinity;
  violation_stalled = 0;
  infeasibility.Reset();
  restarted = false;
  has_feasible_point = false;
  failure.clear();
  start_is_infeasible = false;
  const bool has_problem = ReadProblem();
  if (!observers.empty()) ReportStart();
  state.first_factorization =
      kkt_solver == nullptr ? 0 : kkt_solver->num_factorizations();
  const int linear_solves =
      kkt_solver == nullptr ? 0 : kkt_solver->num_solves();

  state.has_multipliers = guess.lambda.size() > 0;
  if (!(result->config == config)) result->config = config;
  // Only for the stages' shape, since Export overwrites the values. To assign a
  // guess without multipliers every time would free their memory.
  if (!result->solution.SharesShape(guess)) result->solution = guess;
  result->status = SolveStatus::kNumericalFailure;
  result->message.clear();
  result->objective = std::numeric_limits<double>::quiet_NaN();
  result->residuals = KktResiduals();
  if (has_problem && CheckGuess(guess) && Start(guess)) {
    do {
      LoopStatus status;
      {
        const TimeLedger::Scope scope(&ledger, TimeCategory::kOther);
        status = RunLoop(state, [this](SolverState& s) { return Done(s); });
      }
      result->status = Finish(status);
      if (result->status != SolveStatus::kLocallyInfeasible) break;
      if (has_feasible_point) result->status = SolveStatus::kNumericalFailure;
    } while (RestartFromGuess());
    // A relaxation shows only that the sum of violations is stationary. If the
    // sum of their squares does not curve up there, a minimum of that sum has
    // to be close.
    if (result->status == SolveStatus::kLocallyInfeasible &&
        !(evaluator->EvaluateDerivatives(state.current.iterate.x) &&
          (infeasibility.CurvesUp(state.current) ||
           infeasibility.Show(InfeasibilityTest::Look::kAtLast)))) {
      result->status = SolveStatus::kNumericalFailure;
    }
    Export(result);
  } else {
    if (&guess != &result->solution) result->solution = guess;
    result->gains.clear();
    if (start_is_infeasible) result->status = SolveStatus::kLocallyInfeasible;
  }
  GiveShape(&result->solution);
  stats.evaluations = evaluator->counts();
  if (kkt_solver != nullptr) {
    stats.factorizations +=
        kkt_solver->num_factorizations() - state.first_factorization;
    stats.linear_solves += kkt_solver->num_solves() - linear_solves;
  }
  if (!failure.empty()) {
    result->message = failure;
  } else if (result->status == SolveStatus::kNumericalFailure) {
    result->message = ExplainFailure();
  }
  stats.seconds = ledger.Read();
  result->stats = stats;
  observers.OnFinish(*result);
}

// ---- The public class ----

Solver::Solver(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Solver::Solver(Solver&&) noexcept = default;
Solver& Solver::operator=(Solver&&) noexcept = default;
Solver::~Solver() = default;

absl::StatusOr<Solver> Solver::Create(std::unique_ptr<Nlp> problem,
                                      const SolverConfig& config) {
  auto impl = std::make_unique<Impl>(config.threads);
  const absl::Status status = impl->Create(std::move(problem), config);
  if (!status.ok()) return status;
  return Solver(std::move(impl));
}

absl::StatusOr<Solver> Solver::Create(OcpProblem problem,
                                      const SolverConfig& config) {
  auto impl = std::make_unique<Impl>(config.threads);
  const absl::Status status = impl->Create(std::move(problem), config);
  if (!status.ok()) return status;
  return Solver(std::move(impl));
}

SolveResult Solver::Solve(const Trajectory& guess) {
  SolveResult result;
  impl_->Solve(guess, &result);
  return result;
}

void Solver::Solve(const Trajectory& guess, SolveResult* result) {
  impl_->Solve(guess, result);
}

const SolverConfig& Solver::config() const { return impl_->config; }

void Solver::AddObserver(std::shared_ptr<Observer> observer) {
  impl_->observers.Add(std::move(observer));
}

void Solver::RemoveObserver(const Observer* observer) {
  impl_->observers.Remove(observer);
}

Trajectory Solver::MakeTrajectory() const {
  const OcpProblem* problem = impl_->evaluator->ocp_problem();
  if (problem != nullptr) return problem->MakeTrajectory();
  return Trajectory(Eigen::VectorXd::Zero(impl_->evaluator->info().num_points));
}

Nlp* Solver::mutable_nlp() { return impl_->evaluator->nlp(); }

Stage* Solver::mutable_stage(Index k) {
  return &impl_->evaluator->ocp_problem()->stage(k);
}

absl::Status Solver::SetInitialState(const ConstVectorRef& value) {
  OcpProblem* problem = impl_->evaluator->ocp_problem();
  if (problem == nullptr) {
    return absl::FailedPreconditionError(
        "Only an OcpProblem has an initial state");
  }
  if (value.size() != problem->initial_state().size()) {
    return absl::InvalidArgumentError(
        absl::StrCat("The initial state has size ",
                     problem->initial_state().size(), ", not ", value.size()));
  }
  problem->set_initial_state(value);
  return absl::OkStatus();
}

absl::Status Solver::SetLimits(int max_iterations, double max_seconds) {
  if (max_iterations < 0 || !(max_seconds >= 0.0)) {
    return absl::InvalidArgumentError(
        "max_iterations and max_seconds must not be negative");
  }
  impl_->config.max_iterations = max_iterations;
  impl_->config.max_seconds = max_seconds;
  return absl::OkStatus();
}

absl::Status Solver::Feedback(const SolveResult& result, Index k,
                              const ConstVectorRef& state, VectorRef control) {
  const OcpProblem* problem = impl_->evaluator->ocp_problem();
  if (problem == nullptr) {
    return absl::FailedPreconditionError("Only an OcpProblem has feedback");
  }
  const ProblemInfo& info = impl_->evaluator->info();
  if (k < 0 || k >= problem->num_stages()) {
    return absl::InvalidArgumentError(absl::StrCat("There is no stage ", k));
  }
  const StagePoints& at = info.stage_points[k];
  const StageOffsets& s = info.ocp->stages[k];
  if (result.solution.x.size() != info.num_points || state.size() != at.nx ||
      control.size() != s.nu) {
    return absl::InvalidArgumentError(
        "The result, the state or the control has the wrong size");
  }
  const auto x = result.solution.x.segment(at.x, at.nx);
  control = result.solution.x.segment(at.u, s.nu);
  if (!x.allFinite() || !state.allFinite() || !control.allFinite()) {
    return absl::InvalidArgumentError("The result or the state is not finite");
  }
  if (k < static_cast<Index>(result.gains.size()) &&
      result.gains[k].rows() == s.nu && result.gains[k].cols() == s.nx) {
    Eigen::VectorXd& offset = impl_->state_offset;
    offset.resize(s.nx);
    problem->stage(k).structure().state->Difference(x, state, offset);
    control.noalias() += result.gains[k] * offset;
  }
  // `info` holds the bounds of the last solve, from before any shift or change.
  const StageStructure& now = problem->stage(k).structure();
  if (now.u_lower.size() == s.nu) control = control.cwiseMax(now.u_lower);
  if (now.u_upper.size() == s.nu) control = control.cwiseMin(now.u_upper);
  return absl::OkStatus();
}

absl::Status Solver::ShiftHorizon() {
  return ShiftHorizon(nullptr, nullptr, nullptr);
}

absl::Status Solver::ShiftHorizon(std::unique_ptr<Stage> running,
                                  std::unique_ptr<Stage> final,
                                  Trajectory* guess) {
  if (impl_->evaluator->ocp_problem() == nullptr) {
    return absl::FailedPreconditionError(
        "Only an OcpProblem has a horizon to shift");
  }
  Trajectory shifted;
  if (guess != nullptr) {
    shifted = *guess;
    shifted.ShiftHorizon();
  }
  OcpProblem& problem = *impl_->evaluator->ocp_problem();
  absl::StatusOr<OcpProblem::Shifted> undo =
      problem.ShiftHorizonWithUndo(std::move(running), std::move(final),
                                   guess == nullptr ? nullptr : &shifted);
  if (!undo.ok()) return undo.status();
  Trajectory fitted;
  if (guess != nullptr) {
    fitted = problem.MakeTrajectory();
    shifted.CopyTo(&fitted);
  }
  bool rebuilt = false;
  const absl::Status status = impl_->ProblemChanged(&rebuilt);
  if (!status.ok()) {
    impl_->evaluator->ocp_problem()->UndoShift(*std::move(undo));
    if (rebuilt) {
      // Build everything again for the old problem.
      const absl::Status restored = impl_->ProblemChanged(&rebuilt);
      if (!restored.ok()) {
        return absl::InternalError(absl::StrCat(
            "The solver is unusable, because it could not return to the "
            "problem from before a failed shift: ",
            restored.message()));
      }
    }
    return status;
  }
  if (guess != nullptr) *guess = std::move(fitted);
  return status;
}

void Solver::ShiftHorizon(Trajectory* guess) { guess->ShiftHorizon(); }

}  // namespace slop
