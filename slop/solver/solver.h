#pragma once

#include <memory>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "slop/core/types.h"
#include "slop/problem/nlp.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/trajectory.h"
#include "slop/solver/config.h"
#include "slop/solver/observer.h"
#include "slop/solver/results.h"

namespace slop {

// Owns a problem and the memory to solve it. Use from one thread at a time.
class Solver {
 public:
  // Checks the problem and the config, and allocates everything.
  static absl::StatusOr<Solver> Create(std::unique_ptr<Nlp> problem,
                                       const SolverConfig& config);
  static absl::StatusOr<Solver> Create(OcpProblem problem,
                                       const SolverConfig& config);

  Solver(Solver&&) noexcept;
  Solver& operator=(Solver&&) noexcept;
  ~Solver();

  // Runs the algorithm. Trouble is reported in the result's status and message.
  // A guess with multipliers, such as a previous solution, is a warm start. A
  // guess of the wrong size, or with a quaternion whose length is not 1, gives
  // kNumericalFailure.
  SolveResult Solve(const Trajectory& guess);
  // The same into an earlier result, whose memory it uses: from the second call
  // on, interior point and DDP on an OcpProblem allocate nothing, unless the
  // kinds of bounds have changed. `guess` may be `result->solution`.
  void Solve(const Trajectory& guess, SolveResult* result);
  SolveResult Solve(const ConstVectorRef& x) {
    return Solve(Trajectory(Eigen::VectorXd(x)));
  }

  // The config as it runs, with Auto replaced.
  const SolverConfig& config() const;

  // Changes `max_iterations` and `max_seconds`. A controller can solve its
  // first problem to convergence and then limit the iterations per sample.
  absl::Status SetLimits(int max_iterations, double max_seconds = kInfinity);

  // A guess for an OcpProblem, as OcpProblem::MakeTrajectory gives it. Zeros
  // for any other problem, which Solve rejects if it has quaternions.
  Trajectory MakeTrajectory() const;

  void AddObserver(std::shared_ptr<Observer> observer);
  void RemoveObserver(const Observer* observer);

  // ---- Updating between solves ----
  // All bounds may change. Solve accepts any change that a new solver would:
  // where bounds become finite, infinite, equal or different, it sets up its
  // method again, which allocates memory. So a contact force may have limits of
  // [0, 0] in one solve and others in the next. If a hard lower bound is above
  // its upper bound, Solve returns kLocallyInfeasible.
  //
  // Sizes and sparsity must not change, no bound may be NaN, and those of a
  // soft row must not cross. Otherwise Solve returns kNumericalFailure.
  //
  // Every user object gets a NewPoint at the start of each solve.

  // Your own problem object. T must be its type.
  template <typename T>
  T& nlp() {
    return static_cast<T&>(*mutable_nlp());
  }
  template <typename T>
  T& stage(Index k) {
    return static_cast<T&>(*mutable_stage(k));
  }

  // The functions below need an OcpProblem.

  // Changes the initial values of the fixed state coordinates. Entries for free
  // coordinates are ignored.
  absl::Status SetInitialState(const ConstVectorRef& value);

  // The control of stage k at a state that differs from the solution's:
  //
  //   u_k + K_k (state - x_k), inside the bounds of u_k
  //
  // To first order, that is what a new solve would give with the parameters
  // held at their solution. Takes microseconds, so a controller can solve for
  // the predicted state before the sample, and call this once the state is
  // measured. Without gains, K_k is 0. An error means that `result` or `state`
  // has the wrong size or is not finite.
  absl::Status Feedback(const SolveResult& result, Index k,
                        const ConstVectorRef& state, VectorRef control);

  // Moves every stage object one step earlier, dropping the first. The last
  // running stage is repeated, and the final stage stays in place. An error
  // changes nothing.
  //
  // If sizes or constraint groups move with the stages, the solver analyses the
  // problem again. Otherwise it keeps everything.
  absl::Status ShiftHorizon();
  // The same with new stages at the end, or null to do as above, and shifts
  // `guess`, unless it is null, to fit the new problem.
  absl::Status ShiftHorizon(std::unique_ptr<Stage> running,
                            std::unique_ptr<Stage> final, Trajectory* guess);
  // Only a guess: see Trajectory::ShiftHorizon.
  static void ShiftHorizon(Trajectory* guess);

 private:
  struct Impl;
  explicit Solver(std::unique_ptr<Impl> impl);

  Nlp* mutable_nlp();
  Stage* mutable_stage(Index k);

  std::unique_ptr<Impl> impl_;
};

}  // namespace slop
