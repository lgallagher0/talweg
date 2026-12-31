// Runs talweg on one control problem. See bench/nlp/solver_args.h for the
// arguments and bench/common/talweg_config.h for the options, and:
//
//   trace=<path>     Writes a CSV file with one row per iteration.
//   iterates=<path>  Writes every iterate, the guess first: one line each with
//                    the iteration, the objective, the primal residual and x in
//                    the order of flat_ocp.h.
//   manifold=1       Treats unit quaternions as rotations.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "bench/common/repeat.h"
#include "bench/common/solution_file.h"
#include "bench/common/talweg_config.h"
#include "bench/nlp/solver_args.h"
#include "bench/ocp/compiled_stage.h"
#include "bench/ocp/sequence.h"
#include "talweg/solver/observer.h"
#include "talweg/solver/solver.h"
#include "talweg/solver/trace_recorder.h"

namespace {

int Fail(const absl::Status& status) {
  std::fprintf(stderr, "%s\n", std::string(status.message()).c_str());
  return 2;
}

class IterateWriter final : public talweg::Observer {
 public:
  explicit IterateWriter(const std::string& path)
      : file_(std::fopen(path.c_str(), "w")) {}
  ~IterateWriter() override {
    if (file_ != nullptr) std::fclose(file_);
  }
  IterateWriter(const IterateWriter&) = delete;
  IterateWriter& operator=(const IterateWriter&) = delete;

  bool ok() const { return file_ != nullptr; }

  talweg::Action OnIteration(const talweg::IterationView& view) override {
    std::fprintf(file_, "%d %.9g %.9g", view.iteration, view.objective,
                 view.residuals.primal);
    for (const double value : *view.x) std::fprintf(file_, " %.9g", value);
    std::fputc('\n', file_);
    return talweg::Action::kContinue;
  }

 private:
  std::FILE* file_;
};

// Only some stages have a cost, so take the busiest stage.
template <typename Member>
int Largest(const bench::StageUsage& usage, Member member) {
  int largest = 0;
  for (const bench::OcpEvaluationCounts& counts : usage.counts) {
    largest = std::max(largest, counts.*member);
  }
  return largest;
}

int Run(const bench::SolverArgs& args) {
  const auto ocp = bench::CompiledOcp::LoadById(args.problem);
  const absl::StatusOr<talweg::SolverConfig> config =
      bench::MakeTalwegConfig(args);
  if (!config.ok()) return Fail(config.status());
  std::string trace_path, iterates_path;
  bool manifold = false;
  for (const auto& [name, value] : args.options) {
    if (name == "trace") trace_path = value;
    if (name == "iterates") iterates_path = value;
    if (name == "manifold") manifold = value == "1";
  }
  const auto usage = std::make_shared<bench::StageUsage>();
  talweg::OcpProblem problem = bench::MakeOcpProblem(ocp, usage, manifold);
  talweg::Trajectory guess = bench::MakeGuess(*ocp, problem);
  if (bench::Option(args, "perturb_size", "").empty()) {
    bench::PerturbStart(args, &guess.x);
  } else {  // The same starts as the other solvers.
    guess = bench::MakePerturbedGuess(args, ocp, problem);
  }
  // Kept for its list of fixed entries: the solver takes the first one.
  const talweg::OcpProblem shape =
      bench::MakeOcpProblem(ocp, nullptr, manifold);

  const auto start = std::chrono::steady_clock::now();
  absl::StatusOr<talweg::Solver> solver =
      talweg::Solver::Create(std::move(problem), *config);
  if (!solver.ok()) return Fail(solver.status());
  const auto trace = std::make_shared<talweg::TraceRecorder>();
  if (!trace_path.empty()) solver->AddObserver(trace);
  if (!iterates_path.empty()) {
    auto iterates = std::make_shared<IterateWriter>(iterates_path);
    if (!iterates->ok()) {
      return Fail(absl::NotFoundError("cannot write " + iterates_path));
    }
    solver->AddObserver(std::move(iterates));
  }
  const talweg::SolveResult result = solver->Solve(guess);

  bench::SolutionFile solution;
  solution.solve_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  solution.claimed_status = bench::TalwegClaim(result.status);
  solution.message = talweg::ToString(result.status);
  solution.iterations = result.stats.iterations;
  // The clock runs once per evaluation of the whole horizon, as in the other
  // solvers' programs.
  solution.evaluation_seconds = result.stats.seconds.evaluation;
  using Counts = bench::OcpEvaluationCounts;
  solution.objective_evaluations = Largest(*usage, &Counts::objective);
  solution.gradient_evaluations = Largest(*usage, &Counts::gradient);
  solution.constraint_evaluations = Largest(*usage, &Counts::constraints);
  solution.jacobian_evaluations = Largest(*usage, &Counts::jacobian);
  solution.hessian_evaluations = Largest(*usage, &Counts::hessian);
  bench::FlatOcp flat(ocp);
  bench::ToFlat(flat, shape, result.solution, &solution.x, &solution.lambda,
                &solution.z);
  if (!trace_path.empty()) {
    const absl::Status status = trace->Write(trace_path);
    if (!status.ok()) return Fail(status);
  }
  return bench::WriteSolutionFile(args.solution_path, solution) ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
  bench::SolverArgs args;
  if (!bench::ParseSolverArgs(argc, argv, &args)) return 2;
  try {
    int code = 0;
    do {
      code = Run(args);
    } while (code == 0 && bench::Repeat());
    return code;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 2;
  }
}
