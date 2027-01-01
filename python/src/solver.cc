// The solver, its results and observers.
//
// A solve holds Python's lock from start to end, since every function it calls
// is Python's. After each iteration it lets other Python threads have a turn.
// Giving the lock up around each call instead would let a busy thread keep it
// for 5 ms every time.

#include "slop/solver/solver.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "nanobind/stl/function.h"
#include "nanobind/trampoline.h"
#include "python/src/common.h"
#include "python/src/config.h"
#include "python/src/trajectory.h"
#include "slop/solver/check_config.h"
#include "slop/solver/progress_printer.h"
#include "slop/solver/trace_recorder.h"

namespace slop::python {
namespace {

// ---- Results ----

// Lists of fields. Each fails to compile when its struct gets another one.

constexpr auto kResiduals = [](auto& s, auto&& v) {
  auto& [primal, dual, complementarity, scale] = s;
  v("primal", primal);
  v("dual", dual);
  v("complementarity", complementarity);
  v("scale", scale);
};

constexpr auto kEvaluations = [](auto& s, auto&& v) {
  auto& [objective, gradient, residuals, residual_jacobian, constraints,
         jacobian, hessian, finite_difference_probes] = s;
  v("objective", objective);
  v("gradient", gradient);
  v("residuals", residuals);
  v("residual_jacobian", residual_jacobian);
  v("constraints", constraints);
  v("jacobian", jacobian);
  v("hessian", hessian);
  v("finite_difference_probes", finite_difference_probes);
};

constexpr auto kTimings = [](auto& s, auto&& v) {
  auto& [setup, evaluation, linear_algebra, qp, other] = s;
  v("setup", setup);
  v("evaluation", evaluation);
  v("linear_algebra", linear_algebra);
  v("qp", qp);
  v("other", other);
};

constexpr auto kStats = [](auto& s, auto&& v) {
  auto& [iterations, outer_iterations, restoration_iterations, rejected_steps,
         corrections, evaluations, factorizations, linear_solves, qp_iterations,
         max_regularization, seconds] = s;
  v("iterations", iterations);
  v("outer_iterations", outer_iterations);
  v("restoration_iterations", restoration_iterations);
  v("rejected_steps", rejected_steps);
  v("corrections", corrections);
  v("evaluations", evaluations);
  v("factorizations", factorizations);
  v("linear_solves", linear_solves);
  v("qp_iterations", qp_iterations);
  v("max_regularization", max_regularization);
  v("seconds", seconds);
};

// A SolveResult with the solution in memory that views can share.
class Result {
 public:
  explicit Result(SolveResult result)
      : solution(std::move(result.solution)), rest_(std::move(result)) {}

  // Without the solution.
  const SolveResult& rest() const { return rest_; }

  // Calls body(result) with the solution in its place.
  template <typename Body>
  auto WithSolution(const Body& body) {
    std::swap(rest_.solution, solution.entries());
    const auto value = body(static_cast<const SolveResult&>(rest_));
    std::swap(rest_.solution, solution.entries());
    return value;
  }

  SharedTrajectory solution;

 private:
  SolveResult rest_;
};

void BindResultClasses(nb::module_& m) {
  nb::enum_<SolveStatus>(m, "SolveStatus", "See slop/solver/results.h.")
      .value("Converged", SolveStatus::kConverged)
      .value("Acceptable", SolveStatus::kAcceptable)
      .value("LocallyInfeasible", SolveStatus::kLocallyInfeasible)
      .value("Unbounded", SolveStatus::kUnbounded)
      .value("MaxIterations", SolveStatus::kMaxIterations)
      .value("TimeLimit", SolveStatus::kTimeLimit)
      .value("Stopped", SolveStatus::kStopped)
      .value("NumericalFailure", SolveStatus::kNumericalFailure);
  BindResults<KktResiduals>(m, "KktResiduals", kResiduals,
                            "How well the conditions of a solution hold. See "
                            "slop/solver/results.h.");
  BindResults<EvaluationCounts>(m, "EvaluationCounts", kEvaluations,
                                "How often functions were called.");
  BindResults<Timings>(m, "Timings", kTimings, "Seconds.")
      .def("total", &Timings::total);
  BindResults<SolveStats>(m, "SolveStats", kStats,
                          "See slop/solver/results.h.");
  nb::class_<Result>(m, "SolveResult",
                     "What Solve returns. Later solves do not change it.")
      .def_prop_ro("status", [](const Result& r) { return r.rest().status; })
      .def_prop_ro(
          "message", [](const Result& r) { return r.rest().message; },
          "Why the status is NumericalFailure, or which bounds contradict each "
          "other. Empty otherwise.")
      .def_ro("solution", &Result::solution, "Variables and all multipliers.")
      .def_prop_ro(
          "gains", [](const Result& r) { return r.rest().gains; },
          "The feedback gains, one array of controls x states for each stage, "
          "by step coordinate. Only from Riccati, and only with "
          "config.feedback_gains. Makes copies of all.")
      .def_prop_ro("objective",
                   [](const Result& r) { return r.rest().objective; })
      .def_prop_ro("residuals",
                   [](const Result& r) { return r.rest().residuals; })
      .def_prop_ro("stats", [](const Result& r) { return r.rest().stats; })
      .def_prop_ro(
          "config", [](const Result& r) { return Config(r.rest().config); },
          "As run, with Auto replaced.")
      .def("__repr__", [](const Result& r) {
        const SolveResult& s = r.rest();
        return absl::StrCat("SolveResult(", ToString(s.status), " after ",
                            s.stats.iterations, " iterations, objective ",
                            s.objective, s.message.empty() ? "" : ": ",
                            s.message, ")");
      });
}

// ---- Observers ----

// Copies of what the solver shows, so that they can be kept.

struct Iteration : IterationView {
  Iteration() = default;
  explicit Iteration(const IterationView& view) : IterationView(view) {
    if (view.x != nullptr) point = *view.x;
    x = nullptr;
    nlp = nullptr;
    ocp = nullptr;
  }
  Eigen::VectorXd point;
};

constexpr auto kIteration = [](auto& s, auto&& v) {
  auto& view = static_cast<
      std::conditional_t<std::is_const_v<std::remove_reference_t<decltype(s)>>,
                         const IterationView&, IterationView&>>(s);
  auto& [iteration, in_restoration, objective, residuals, step_length,
         step_size, trials, mu, rho, nu, radius, damping, regularization,
         evaluations, factorizations, qp_iterations, seconds, x, nlp, ocp] =
      view;
  v("iteration", iteration);
  v("in_restoration", in_restoration);
  v("objective", objective);
  v("residuals", residuals);
  v("step_length", step_length);
  v("step_size", step_size);
  v("trials", trials);
  v("mu", mu);
  v("rho", rho);
  v("nu", nu);
  v("radius", radius);
  v("damping", damping);
  v("regularization", regularization);
  v("evaluations", evaluations);
  v("factorizations", factorizations);
  v("qp_iterations", qp_iterations);
  v("seconds", seconds);
};

constexpr auto kTrial = [](auto& s, auto&& v) {
  auto& [iteration, is_correction, step_length, objective, infeasibility,
         accepted, reason] = s;
  v("iteration", iteration);
  v("is_correction", is_correction);
  v("step_length", step_length);
  v("objective", objective);
  v("infeasibility", infeasibility);
  v("accepted", accepted);
  v("reason", reason);
};

struct Row {
  Iteration view;
  int undefined = 0;
  int insufficient_decrease = 0;
  int filter = 0;
  int corrections = 0;
};

constexpr auto kRow = [](auto& s, auto&& v) {
  auto& [view, undefined, insufficient_decrease, filter, corrections] = s;
  v("view", view);
  v("undefined", undefined);
  v("insufficient_decrease", insufficient_decrease);
  v("filter", filter);
  v("corrections", corrections);
};

// An observer written in Python.
class PythonObserver final : public Observer {
 public:
  NB_TRAMPOLINE(Observer);

  Interest interest() const override { NB_OVERRIDE(interest); }
  Action OnIteration(const IterationView& view) override {
    const nb::object action =
        Call("OnIteration", [&] { return nb::cast(Iteration(view)); });
    // A method without a return statement goes on.
    if (action.is_none()) return Action::kContinue;
    // A cast would make an Action of True.
    if (!action.type().is(nb::type<Action>())) {
      throw nb::type_error(
          ("OnIteration has to return an Action or None, not " + Repr(action))
              .c_str());
    }
    return nb::cast<Action>(action);
  }
  void OnTrial(const TrialView& view) override {
    Call("OnTrial", [&] { return nb::cast(view, nb::rv_policy::copy); });
  }
  void OnStart(const StartView& view) override {
    Call("OnStart", [&] { return nb::cast(view, nb::rv_policy::copy); });
  }
  void OnFinish(const SolveResult& result) override {
    Call("OnFinish", [&] { return nb::cast(Result(result)); });
  }

 private:
  // The argument is only made if the method exists.
  template <typename Make>
  nb::object Call(const char* name, const Make& make) const {
    nb::detail::ticket ticket(nb_trampoline, name, nb::detail::str_hash(name),
                              false);
    if (!ticket.key.is_valid()) return nb::none();
    return nb_trampoline.base().attr(ticket.key)(make());
  }
};

// Ends a solve at Ctrl-C, and lets other threads run if they wait.
class Turn final : public Observer {
 public:
  Action OnIteration(const IterationView&) override {
    if (PyErr_CheckSignals() != 0) throw nb::python_error();
    nb::gil_scoped_release release;
    return Action::kContinue;
  }
};

void BindObservers(nb::module_& m) {
  nb::enum_<Interest>(m, "Interest", nb::is_flag(),
                      "Which events an Observer gets. Only C++ reports "
                      "subproblems.")
      .value("None_", Interest::kNone)
      .value("Iterations", Interest::kIterations)
      .value("Trials", Interest::kTrials);
  nb::enum_<Action>(m, "Action", "What OnIteration returns.")
      .value("Continue", Action::kContinue)
      .value("Stop", Action::kStop);
  nb::enum_<RejectReason>(m, "RejectReason", "Why a trial was turned down.")
      .value("None_", RejectReason::kNone)
      .value("Undefined", RejectReason::kUndefined)
      .value("InsufficientDecrease", RejectReason::kInsufficientDecrease)
      .value("Filter", RejectReason::kFilter);

  const char* see = "See slop/solver/observer.h.";
  BindResults<Iteration>(m, "IterationView", kIteration, see)
      .def_prop_ro(
          "x",
          [](const Iteration& view) -> std::optional<Eigen::VectorXd> {
            if (view.point.size() == 0) return std::nullopt;
            return view.point;
          },
          "The variables, or None in rows of a TraceRecorder.");
  BindResults<TrialView>(m, "TrialView", kTrial, see);
  nb::class_<StartView>(m, "StartView", see)
      .def_ro("num_variables", &StartView::num_variables)
      .def_ro("num_bounds", &StartView::num_bounds)
      .def_ro("num_equalities", &StartView::num_equalities)
      .def_ro("num_inequalities", &StartView::num_inequalities);

  nb::class_<Observer, PythonObserver>(
      m, "Observer",
      "Watches a solve without changing it. Derive from it, and define the "
      "methods you need:\n\n"
      "    class History(slop.Observer):\n"
      "      def OnStart(self, view): self.rows = []\n"
      "      def OnIteration(self, view):\n"
      "        self.rows.append((view.objective, view.residuals.primal))\n\n"
      "Views are copies, so they can be kept. Methods must not call the "
      "solver. An exception ends the solve. The method interest() says which "
      "events to report: iterations, unless it returns something else.")
      .def(nb::init<>())
      .def("interest", &Observer::interest)
      .def(
          "OnStart", [](Observer&, const StartView&) {}, "view"_a)
      .def(
          "OnIteration",
          [](Observer&, const Iteration&) { return Action::kContinue; },
          "view"_a,
          "The starting point as iteration 0, and the point after each "
          "iteration. Action.Stop ends the solve.",
          nb::sig("def OnIteration(self, view: IterationView) -> Action | "
                  "None"))
      .def(
          "OnTrial", [](Observer&, const TrialView&) {}, "view"_a)
      .def("OnFinish", [](Observer&, const Result&) {}, "result"_a);

  const ProgressOptions defaults;
  nb::class_<ProgressPrinter, Observer>(
      m, "ProgressPrinter",
      "Prints a table with one line per iteration, and the result.")
      .def(
          "__init__",
          [](ProgressPrinter* self,
             std::optional<std::function<void(const std::string&)>> write,
             int every, bool trials) {
            if (every < 1) throw nb::value_error("every must be positive");
            if (!write.has_value()) {
              // So that lines appear in notebooks, and in order.
              write = [](const std::string& line) { nb::print(line.c_str()); };
            }
            new (self) ProgressPrinter(
                {.write = *std::move(write), .every = every, .trials = trials});
          },
          "write"_a = nb::none(), "every"_a = defaults.every,
          "trials"_a = defaults.trials,
          "`write` gets each line; print if None. Prints iterations 0, every, "
          "2 * every, ... `trials` adds a line for each trial point.");

  BindResults<Row>(m, "TraceRow", kRow,
                   "One iteration, and how many trials were turned down on the "
                   "way there, by reason.");
  nb::class_<TraceRecorder, Observer>(
      m, "TraceRecorder",
      "Records one row per iteration, for convergence plots:\n\n"
      "    trace = slop.TraceRecorder()\n"
      "    solver.AddObserver(trace)\n"
      "    solver.Solve(guess)\n"
      "    primal = [row.view.residuals.primal for row in trace.rows()]\n\n"
      "Each solve starts over.")
      .def(nb::init<>())
      .def("rows",
           [](const TraceRecorder& self) {
             std::vector<Row> rows;
             for (const TraceRecorder::Row& from : self.rows()) {
               const auto& [view, undefined, insufficient, filter,
                            corrections] = from;
               rows.push_back({Iteration(view), undefined, insufficient, filter,
                               corrections});
             }
             return rows;
           })
      .def("ToCsv", &TraceRecorder::ToCsv, "With a header line.")
      .def(
          "Write",
          [](const TraceRecorder& self, const std::string& path) {
            Check(self.Write(path));
          },
          "path"_a);
}

// ---- The solver ----

ConfigIssue ThreadsIssue(const SolverConfig& config) {
  return {"threads",
          absl::StrCat(
              "functions from Python run on one thread only, since CasADi "
              "crashes in others, but got ",
              config.threads,
              ". Set threads = 1. To use more processors, solve different "
              "problems in several processes, or write the functions in C++"),
          IssueKind::kNotSupported};
}

template <typename Problem>
std::vector<ConfigIssue> CheckAll(const Problem& problem,
                                  const Config& config) {
  Check(problem.Validate());
  const SolverConfig c = config.Get();
  std::vector<ConfigIssue> issues = CheckConfig(problem, c);
  if (c.threads > 1) issues.push_back(ThreadsIssue(c));
  return issues;
}

// Python code runs during a solve, in functions, observers and other threads.
// It must not come back to the same solver.
class GuardedSolver {
 public:
  explicit GuardedSolver(Solver solver) : solver_(std::move(solver)) {
    solver_.AddObserver(std::make_shared<Turn>());
  }

  template <typename Body>
  auto Use(const Body& body) {
    if (busy_) {
      throw std::runtime_error(
          "this solver is running. Observers, functions and other threads "
          "cannot use it until Solve returns");
    }
    struct Busy {
      explicit Busy(bool* flag) : flag(flag) { *flag = true; }
      ~Busy() { *flag = false; }
      bool* flag;
    } busy(&busy_);
    return body(solver_);
  }

 private:
  Solver solver_;
  bool busy_ = false;  // Guarded by Python's lock.
};

template <typename Problem>
GuardedSolver Create(const Problem& problem, const Config& config) {
  Check(ToStatus(CheckAll(problem, config)));
  return GuardedSolver(Check(Solver::Create(problem.Clone(), config.Get())));
}

void BindSolvers(nb::module_& m) {
  nb::enum_<IssueKind>(m, "IssueKind")
      .value("Invalid", IssueKind::kInvalid)
      .value("NotSupported", IssueKind::kNotSupported);
  nb::class_<ConfigIssue>(m, "ConfigIssue",
                          "Why a config does not fit a problem.")
      .def_ro("field", &ConfigIssue::field)
      .def_ro("message", &ConfigIssue::message)
      .def_ro("kind", &ConfigIssue::kind)
      .def("__repr__", [](const ConfigIssue& issue) {
        return absl::StrCat(issue.field, ": ", issue.message);
      });
  m.def("CheckConfig", &CheckAll<Nlp>, "problem"_a, "config"_a,
        "Every reason why the config cannot run. Empty means that it can.");
  m.def("CheckConfig", &CheckAll<OcpProblem>, "problem"_a, "config"_a);

  const char* create =
      "Checks the problem and the config, and allocates everything. Raises "
      "ValueError with every reason if they do not fit. Copies the problem, so "
      "it can be used again.";
  nb::class_<GuardedSolver>(
      m, "Solver",
      "Owns a problem and the memory to solve it.\n\n"
      "    solver = slop.Solver.Create(problem, "
      "slop.presets.InteriorPoint())\n"
      "    solver.AddObserver(slop.ProgressPrinter())\n"
      "    result = solver.Solve(solver.MakeTrajectory())\n\n"
      "The problem comes from an NlpBuilder or is an OcpProblem. Names and "
      "rules are those of C++: see slop/solver/solver.h. One solver is used "
      "by one thread at a time, and other Python threads get a turn after each "
      "iteration.")
      .def_static("Create", &Create<Nlp>, "problem"_a, "config"_a, create)
      .def_static("Create", &Create<OcpProblem>, "problem"_a, "config"_a,
                  create)
      .def(
          "Solve",
          [](GuardedSolver& self, const SharedTrajectory& guess) {
            // A function may write to the guess meanwhile.
            const Trajectory start = guess.get();
            return self.Use(
                [&](Solver& solver) { return Result(solver.Solve(start)); });
          },
          "guess"_a,
          "Runs the algorithm. Trouble is reported in the result's status and "
          "message. A guess with multipliers, such as an earlier solution, is "
          "a warm start. Exceptions in your functions and Ctrl-C end the "
          "solve and are raised here.")
      .def(
          "Solve",
          [](GuardedSolver& self, const Vector& x) {
            return self.Use(
                [&](Solver& solver) { return Result(solver.Solve(x.value)); });
          },
          "x"_a)
      .def(
          "config",
          [](GuardedSolver& self) {
            return self.Use(
                [](Solver& solver) { return Config(solver.config()); });
          },
          "The config as it runs, with Auto replaced. A copy.")
      .def(
          "SetLimits",
          [](GuardedSolver& self, int max_iterations, double max_seconds) {
            self.Use([&](Solver& solver) {
              Check(solver.SetLimits(max_iterations, max_seconds));
            });
          },
          "max_iterations"_a, "max_seconds"_a = kInfinity)
      .def(
          "MakeTrajectory",
          [](GuardedSolver& self) {
            return self.Use([](Solver& solver) {
              return SharedTrajectory(solver.MakeTrajectory());
            });
          },
          "A guess to fill in.")
      .def(
          "AddObserver",
          [](GuardedSolver& self, std::shared_ptr<Observer> observer) {
            self.Use([&](Solver& solver) {
              solver.AddObserver(std::move(observer));
            });
          },
          "observer"_a)
      .def(
          "RemoveObserver",
          [](GuardedSolver& self, const Observer& observer) {
            self.Use([&](Solver& solver) { solver.RemoveObserver(&observer); });
          },
          "observer"_a)
      .def(
          "SetInitialState",
          [](GuardedSolver& self, const Vector& value) {
            self.Use([&](Solver& solver) {
              Check(solver.SetInitialState(value.value));
            });
          },
          "value"_a, "Changes the values of the fixed entries.")
      .def(
          "Feedback",
          [](GuardedSolver& self, Result& result, Index k,
             const Vector& state) {
            return self.Use([&](Solver& solver) {
              Eigen::VectorXd control;
              if (k >= 0 && k < result.solution.get().num_stages()) {
                control.resize(result.solution.get().control(k).size());
              }
              Check(result.WithSolution([&](const SolveResult& r) {
                return solver.Feedback(r, k, state.value, control);
              }));
              return control;
            });
          },
          "result"_a, "k"_a, "state"_a,
          "The control of stage k at a state that differs from the "
          "solution's: u_k + K_k (state - x_k), inside the bounds.")
      .def(
          "ShiftHorizon",
          [](GuardedSolver& self, const Stage* running, const Stage* final,
             SharedTrajectory* guess) {
            self.Use([&](Solver& solver) {
              Check(solver.ShiftHorizon(
                  running == nullptr ? nullptr : running->Clone(),
                  final == nullptr ? nullptr : final->Clone(),
                  guess == nullptr ? nullptr : &guess->Replace()));
            });
          },
          "running"_a = nb::none(), "final"_a = nb::none(),
          "guess"_a = nb::none(),
          "Moves every stage one step earlier, dropping the first. The last "
          "running stage is repeated, or replaced by `running`. The final "
          "stage stays, or is replaced by `final`. Shifts `guess` to fit.");
}

}  // namespace

void BindSolver(nb::module_& m) {
  BindResultClasses(m);
  BindObservers(m);
  BindSolvers(m);
}

}  // namespace slop::python
