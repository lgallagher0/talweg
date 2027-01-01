// The parts of an iteration that differ between algorithms, and the state they
// share. docs/internals.md shows the order of calls.

#pragma once

#include <chrono>
#include <functional>
#include <optional>
#include <string>

#include "slop/core/stored_matrix.h"
#include "slop/core/timing.h"
#include "slop/core/types.h"
#include "slop/linalg/kkt.h"
#include "slop/problem/evaluator.h"
#include "slop/problem/trajectory.h"
#include "slop/solver/config.h"
#include "slop/solver/formulation.h"
#include "slop/solver/iterate.h"
#include "slop/solver/observer.h"
#include "slop/solver/results.h"

namespace slop {

struct SolverState;

// ---- Hessian ----

// Supplies the Hessian of the Lagrangian, for one choice of Curvature.
class HessianModel {
 public:
  virtual ~HessianModel() = default;

  // Forgets everything learned. At the start of a solve and after restoration.
  virtual void Reset() {}

  // Around the move from state.current to an accepted state.trial. In the first
  // call, derivatives are still those of current; in the second, those of the
  // new point. The move may be called off after the first call, which then
  // comes again with another state.trial. Quasi-Newton methods form both
  // gradients of the Lagrangian with the new multipliers, so they need both.
  virtual void BeforeMove(const SolverState& /*state*/) {}
  virtual void AfterMove(const SolverState& /*state*/) {}

  // The Hessian at state.current. Returns false if it is undefined there.
  [[nodiscard]] virtual bool Evaluate(SolverState& state,
                                      HessianView* view) = 0;

  // After Evaluate, at the same point, if its Hessian had the wrong inertia:
  // leaves out parts that may be to blame, in the same matrix. Returns false,
  // and changes nothing, if there are none. `shifted` says that a small shift
  // was not enough either.
  virtual bool Simplify(SolverState& /*state*/, bool /*shifted*/) {
    return false;
  }
};

// ---- Computing a step ----

struct StepRequest {
  double radius = kInfinity;  // Trust region: |dx_j| <= radius * step_size[j].
  double damping = 0.0;       // LM.
  // At least this much Hessian shift. A line search asks for more when the last
  // step was too long to be any use, because the matrix was almost singular.
  double min_shift = 0.0;
};

enum class StepStatus {
  kOk,
  // The linearized constraints contradict each other, perhaps only within the
  // radius. The relaxation takes over.
  kInfeasible,
  // Not usable, and the step solver may not add a shift itself: raise the
  // damping. Only with LM and NoConvexification.
  kIndefinite,
  kFailed,
};

// Computes full steps at state.current. One implementation solves a KKT system,
// the other a QP or LP.
class StepSolver {
 public:
  virtual ~StepSolver() = default;

  // Forgets everything learned, such as shifts that worked. At the start of a
  // solve, so that equal solves take equal paths.
  virtual void Reset() {}

  // Once for each new current point, and again after Formulation::Update
  // changed something: evaluates the Hessian and forgets the last step.
  virtual StepStatus Prepare(SolverState& state) = 0;

  // Computes a step. May be called many times with different requests, and
  // reuses what it can. The KKT solver finds the convexification shift in here.
  virtual StepStatus Compute(const StepRequest& request, SolverState& state,
                             Step* step) = 0;

  // A second-order correction: the last step again, with the same matrices,
  // request and shift, but as if the exact and augmented Lagrangian rows had
  // the values `rows` at the current point. A QP also corrects kPenalized rows.
  // The caller passes c(trial) - alpha * J dx, and dx is the whole corrected
  // step, not an addition to the last one. Other rows of `rows` are ignored.
  virtual StepStatus Correct(const ConstVectorRef& rows, SolverState& state,
                             Step* step) = 0;
};

// ---- Applying a step ----

class StepApplier {
 public:
  virtual ~StepApplier() = default;

  // Moves the guess to a point that steps can start from, before the first
  // evaluation. A rollout simulates the guess's controls.
  virtual void PreparePoint(Evaluator& /*evaluator*/, Iterate* /*iterate*/) {}

  // Fills every field of `trial`, except for projected slacks. `primal` and
  // `dual` are step lengths: see Step::max_primal. Returns false if the point
  // is undefined, which only a rollout can tell.
  [[nodiscard]] virtual bool Apply(const Point& current, const Step& step,
                                   double primal, double dual,
                                   Evaluator& evaluator, Iterate* trial) = 0;
};

// ---- Acceptance ----

struct Verdict {
  bool accepted = false;
  RejectReason reason = RejectReason::kNone;
  // Decrease of what the method compares. Their ratio drives LM damping.
  double predicted = 0.0;
  double actual = 0.0;
};

// Compares measures of the current and trial points. Knows nothing about the
// method that made the step.
class StepAcceptance {
 public:
  virtual ~StepAcceptance() = default;

  // The inner problem is new: empties a filter, resets nu. `current` is
  // measured in the new problem.
  virtual void Reset(const Measures& current) = 0;

  // After each newly computed step, before its first Test. A merit function
  // raises nu here.
  virtual void StartStep(const Measures& /*current*/,
                         const StepModel& /*model*/) {}

  // Changes nothing.
  virtual Verdict Test(const Measures& current, const Measures& trial,
                       const StepModel& model, double alpha) const = 0;

  // The step is taken. A filter adds `current` if it has to.
  virtual void Accept(const Measures& /*current*/, const Measures& /*trial*/,
                      const StepModel& /*model*/, double /*alpha*/) {}

  // Step lengths below this cannot succeed, so the relaxation should start.
  virtual double MinStep(const Measures& /*current*/,
                         const StepModel& /*model*/) const {
    return 0.0;
  }

  // For restoration. The first bans the point it starts from. The second tells
  // whether restoration may end at `trial`.
  virtual void StartRestoration(const Measures& /*current*/) {}
  virtual bool AcceptsAfterRestoration(const Measures& current,
                                       const Measures& trial) const {
    return trial.infeasibility < current.infeasibility;
  }

  virtual double nu() const { return 0.0; }  // For logs.
};

// ---- Mechanism ----

enum class AdvanceStatus {
  // state.trial is the next point, Accept has been called, and the derivatives
  // are those of the new point.
  kAccepted,
  kNoStep,      // Every step was rejected. The relaxation takes over.
  kInfeasible,  // See StepStatus. The relaxation takes over.
  kFailed,      // At an infeasible point, the relaxation takes over.
};

// Finds the next point: computes steps, shortens them, corrects them.
class StepMechanism {
 public:
  virtual ~StepMechanism() = default;
  virtual void Reset() {}  // At the start of a solve.

  // state.current is prepared.
  virtual AdvanceStatus Advance(SolverState& state) = 0;
};

// ---- Relaxation ----

enum class RelaxationStatus {
  // state.trial is a better point. The loop goes on from it, after resetting
  // the Hessian model and the mechanism. Acceptance keeps its history.
  kReturned,
  kLocallyInfeasible,
  kOutOfBudget,  // Iterations, time, or an observer. state.stop says which.
  kFailed,
};

class RelaxationMethod {
 public:
  virtual ~RelaxationMethod() = default;
  virtual RelaxationStatus Run(SolverState& state) = 0;
};

// ---- Shared state ----

// One per loop. Restoration makes a second one, which shares the first group
// of pointers. Nothing here is owned.
struct SolverState {
  // Shared by nested loops.
  const SolverConfig* config = nullptr;
  Evaluator* evaluator = nullptr;
  KktSolver* kkt_solver = nullptr;  // Analyzed. Null if the config needs none.
  SolveStats* stats = nullptr;
  ObserverList* observers = nullptr;
  TimeLedger* ledger = nullptr;
  int first_factorization = 0;  // num_factorizations() before the solve.
  std::chrono::steady_clock::time_point start;
  std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::time_point::max();

  // One choice from each row of the config.
  Formulation* formulation = nullptr;
  HessianModel* hessian_model = nullptr;
  StepSolver* step_solver = nullptr;
  StepApplier* applier = nullptr;
  StepMechanism* mechanism = nullptr;
  StepAcceptance* acceptance = nullptr;
  RelaxationMethod* relaxation = nullptr;  // Null means none.

  Point current;  // Derivatives in the evaluator belong to it.
  Point trial;
  Step step;
  Eigen::VectorXd lagrangian_gradient;  // At current. See Formulation.
  KktResiduals residuals;               // At current.

  // Counts the changes made by Formulation::Update. Measures from before a
  // change cannot be compared with later ones.
  int inner_problem = 0;

  // KktSolver::num_factorizations() after the last accepted step, or -1 if that
  // step came from a relaxation. If it is still the same, the factorization
  // belongs to that step.
  int step_factorization = -1;

  // For the log of this iteration.
  double step_length = 0.0;
  int trials = 0;
  double radius = 0.0;
  double damping = 0.0;

  // Scratch space, so that nothing is allocated after the first solve.
  Trajectory parameters;  // For mu and rho.
  KktSystem scratch_system;
  Eigen::VectorXd scratch_rhs;
  Eigen::VectorXd scratch_solution;

  bool in_restoration = false;
  bool has_multipliers = false;  // The user's guess came with some.
  // The next iteration goes to the relaxation without looking for a step.
  bool start_relaxation = false;
  // Set when the solve must end, with the status to report.
  std::optional<SolveStatus> stop;
  // Why a solver of subproblems could not start, for the user.
  std::string failure;

  void Resize();  // From evaluator->info().
};

// What the user minimizes, in the user's units: with the losses of residuals
// and the penalties of soft constraints.
double UserObjective(const ProblemInfo& info, const Values& values);

// Applies `step` and evaluates the result into state.trial, ready for Test.
// Counts a trial. Returns false if the point is undefined.
[[nodiscard]] bool EvaluateTrial(SolverState& state, const Step& step,
                                 double primal, double dual);

// Evaluates derivatives at state.trial, once a test has accepted it and before
// StepAcceptance::Accept. Returns false if they are undefined there; then those
// of state.current are back in place, and the trial counts as kUndefined. Calls
// HessianModel::BeforeMove. Every mechanism has to call this.
[[nodiscard]] bool EvaluateTrialDerivatives(SolverState& state);

// Tells observers about the trial point in state.trial, and counts it if it was
// rejected. Every mechanism calls this once per trial.
void ReportTrial(SolverState& state, const Verdict& verdict, double step_length,
                 bool is_correction = false);

enum class LoopStatus {
  kDone,  // `done` returned true.
  kLocallyInfeasible,
  kStopped,  // See state.stop.
  kFailed,
};

// The iteration loop, from an initialized state.current whose values, measures
// and derivatives are up to date. `done` is asked before each iteration, with
// lagrangian_gradient and residuals up to date. Solver uses the convergence
// test, and restoration its own condition.
LoopStatus RunLoop(SolverState& state,
                   const std::function<bool(SolverState&)>& done);

}  // namespace slop
