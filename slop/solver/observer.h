#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "slop/core/types.h"
#include "slop/linalg/kkt.h"
#include "slop/problem/evaluator.h"
#include "slop/problem/nlp.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/stage.h"
#include "slop/qp/qp_backend.h"
#include "slop/solver/results.h"

namespace slop {

enum class Interest : unsigned {
  kNone = 0,
  kIterations = 1,
  kTrials = 2,
  kSubproblems = 4,
};
constexpr Interest operator|(Interest a, Interest b) {
  return static_cast<Interest>(static_cast<unsigned>(a) |
                               static_cast<unsigned>(b));
}
constexpr bool Includes(Interest set, Interest event) {
  return (static_cast<unsigned>(set) & static_cast<unsigned>(event)) != 0;
}

enum class Action { kContinue, kStop };

enum class RejectReason {
  kNone,
  kUndefined,             // NaN or infinity.
  kInsufficientDecrease,  // Of the merit function, or of f in a filter.
  kFilter,                // Dominated by the filter, or outside the funnel.
};

// Views are valid only during the callback.

// The problem and the method, before the first iteration.
struct StartView {
  // One of these is set.
  const Nlp* nlp = nullptr;
  const OcpProblem* ocp = nullptr;

  Index num_variables = 0;     // Step coordinates, controls included.
  Index num_bounds = 0;        // Variables with a bound.
  Index num_equalities = 0;    // Rows, those of the dynamics included.
  Index num_inequalities = 0;  // Rows.

  const SolverConfig* config = nullptr;  // As it runs, with Auto replaced.
};

// The accepted point after each iteration, and the starting point as iteration
// 0. In the user's units unless noted.
struct IterationView {
  int iteration = 0;
  bool in_restoration = false;
  double objective = 0.0;  // As in SolveResult.
  KktResiduals residuals;

  double step_length = 0.0;
  double step_size = 0.0;       // Largest entry of the full step.
  int trials = 0;               // Trial points this iteration took.
  double mu = 0.0;              // Barrier. 0 if unused, here and below.
  double rho = 0.0;             // Largest augmented Lagrangian penalty.
  double nu = 0.0;              // Weight of exact rows in the merit function.
  double radius = 0.0;          // Trust region.
  double damping = 0.0;         // LM.
  double regularization = 0.0;  // Hessian shift.

  // Totals since the start of the solve.
  EvaluationCounts evaluations;
  int factorizations = 0;  // Without those inside QP solvers.
  int qp_iterations = 0;
  double seconds = 0.0;  // Since the start of the solve.

  const Eigen::VectorXd* x = nullptr;
  // One of these is set. The objects are at `x`.
  const Nlp* nlp = nullptr;
  const OcpProblem* ocp = nullptr;

  // Your own stage object.
  template <typename T>
  const T& stage(Index k) const {
    return static_cast<const T&>(ocp->stage(k));
  }
};

struct TrialView {
  int iteration = 0;
  bool is_correction = false;
  double step_length = 0.0;
  // Of the inner problem, and scaled: phi and theta.
  double objective = 0.0;
  double infeasibility = 0.0;
  bool accepted = false;
  RejectReason reason = RejectReason::kNone;
};

// The KKT system or QP about to be solved. One of the two is set.
struct SubproblemView {
  int iteration = 0;
  const KktSystem* kkt = nullptr;
  const Eigen::VectorXd* rhs = nullptr;  // With kkt.
  const QpProblem* qp = nullptr;

  // Saves it as text, to build test sets for the inner solvers.
  absl::Status Write(const std::string& path) const;
};

// Watches a solve without changing it. Callbacks run on the solver's thread,
// between evaluations, and the solve waits for them. They may read the views
// and stop the solve, but not call the solver. To draw in another thread, copy
// *view.x and what else it needs, and hand that over.
class Observer {
 public:
  virtual ~Observer() = default;

  // Which of the three events below to report. Read once, when a solve starts.
  virtual Interest interest() const { return Interest::kIterations; }
  virtual Action OnIteration(const IterationView& /*view*/) {
    return Action::kContinue;
  }
  virtual void OnTrial(const TrialView& /*view*/) {}
  virtual void OnSubproblem(const SubproblemView& /*view*/) {}

  // Each is called once per solve, even if it fails at once, runs out of time
  // or is stopped.
  virtual void OnStart(const StartView& /*view*/) {}
  virtual void OnFinish(const SolveResult& /*result*/) {}
};

// How the solver calls its observers. An algorithm asks wants() before it does
// any work to fill in a view.
class ObserverList {
 public:
  void Add(std::shared_ptr<Observer> observer) {
    observers_.push_back({std::move(observer), Interest::kNone});
  }
  void Remove(const Observer* observer) {
    std::erase_if(observers_, [observer](const Entry& entry) {
      return entry.observer.get() == observer;
    });
  }
  bool empty() const { return observers_.empty(); }

  void OnStart(const StartView& view) {
    all_ = Interest::kNone;
    for (Entry& entry : observers_) {
      entry.interest = entry.observer->interest();
      all_ = all_ | entry.interest;
      entry.observer->OnStart(view);
    }
  }
  void OnFinish(const SolveResult& result) const {
    for (const Entry& entry : observers_) entry.observer->OnFinish(result);
  }
  bool wants(Interest event) const { return Includes(all_, event); }

  Action OnIteration(const IterationView& view) const {
    Action action = Action::kContinue;
    for (const Entry& entry : observers_) {
      if (Includes(entry.interest, Interest::kIterations) &&
          entry.observer->OnIteration(view) == Action::kStop) {
        action = Action::kStop;
      }
    }
    return action;
  }
  void OnTrial(const TrialView& view) const {
    for (const Entry& entry : observers_) {
      if (Includes(entry.interest, Interest::kTrials)) {
        entry.observer->OnTrial(view);
      }
    }
  }
  void OnSubproblem(const SubproblemView& view) const {
    for (const Entry& entry : observers_) {
      if (Includes(entry.interest, Interest::kSubproblems)) {
        entry.observer->OnSubproblem(view);
      }
    }
  }

 private:
  struct Entry {
    std::shared_ptr<Observer> observer;
    Interest interest;
  };
  std::vector<Entry> observers_;
  Interest all_ = Interest::kNone;
};

}  // namespace slop
