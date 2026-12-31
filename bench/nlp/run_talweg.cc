// Runs talweg on one benchmark problem. See solver_args.h for the arguments and
// common/talweg_config.h for the options, and:
//
//   layout=dense      The default is sparse.
//   trace=<path>      Writes a CSV file with one row per iteration.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "bench/common/repeat.h"
#include "bench/common/solution_file.h"
#include "bench/common/talweg_config.h"
#include "bench/nlp/nlp_problem.h"
#include "bench/nlp/solver_args.h"
#include "bench/nlp/talweg_nlp.h"
#include "talweg/solver/solver.h"
#include "talweg/solver/trace_recorder.h"

namespace {

std::vector<double> ToVector(const Eigen::VectorXd& v, int size) {
  std::vector<double> out(v.data(), v.data() + v.size());
  // An empty vector means "unknown", which the checker must not accept.
  if (out.empty()) out.assign(size, std::nan(""));
  return out;
}

int Fail(const absl::Status& status) {
  std::fprintf(stderr, "%s\n", std::string(status.message()).c_str());
  return 2;
}

int Run(const bench::SolverArgs& args,
        const std::shared_ptr<bench::NlpProblem>& problem) {
  bool dense = false;
  for (const auto& [name, value] : args.options) {
    if (name == "layout") dense = value == "dense";
  }
  const absl::StatusOr<talweg::SolverConfig> config =
      bench::MakeTalwegConfig(args);
  if (!config.ok()) return Fail(config.status());

  auto nlp = std::make_unique<bench::TalwegNlp>(problem, dense);
  Eigen::VectorXd start = nlp->start();
  bench::PerturbStart(args, &start);
  const auto begin = std::chrono::steady_clock::now();
  absl::StatusOr<talweg::Solver> solver =
      talweg::Solver::Create(std::move(nlp), *config);
  if (!solver.ok()) return Fail(solver.status());
  std::string trace_path;
  for (const auto& [name, value] : args.options) {
    if (name == "trace") trace_path = value;
  }
  const auto trace = std::make_shared<talweg::TraceRecorder>();
  if (!trace_path.empty()) solver->AddObserver(trace);
  const talweg::SolveResult result = solver->Solve(start);

  bench::SolutionFile solution;
  solution.solve_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
          .count();
  solution.claimed_status = bench::TalwegClaim(result.status);
  solution.message = talweg::ToString(result.status);
  solution.iterations = result.stats.iterations;
  // Counted by the problem, not by talweg.
  const bench::EvaluationCounts& counts = problem->counts();
  solution.evaluation_seconds = problem->seconds();
  solution.objective_evaluations = counts.objective;
  solution.gradient_evaluations = counts.gradient;
  solution.constraint_evaluations = counts.constraints;
  solution.jacobian_evaluations = counts.jacobian;
  solution.hessian_evaluations = counts.hessian;
  const talweg::Timings& seconds = result.stats.seconds;
  solution.details = {
      {"setup_seconds", seconds.setup},
      {"evaluation_seconds", seconds.evaluation},
      {"linear_algebra_seconds", seconds.linear_algebra + seconds.qp},
      {"other_seconds", seconds.other},
      {"factorizations", result.stats.factorizations}};
  solution.x = ToVector(result.solution.x, problem->num_variables());
  solution.lambda =
      ToVector(result.solution.lambda, problem->num_constraints());
  solution.z = ToVector(result.solution.z, problem->num_variables());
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
  std::string error;
  std::shared_ptr<bench::NlpProblem> problem =
      bench::OpenProblem(args.problem, &error);
  if (problem == nullptr) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 2;
  }
  int code = 0;
  do {
    code = Run(args, problem);
  } while (code == 0 && bench::Repeat());
  return code;
}
