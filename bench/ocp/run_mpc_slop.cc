// Runs slop on a recorded sequence, with one solver as long as the structure
// stays the same.
//
//   run_mpc_slop <sequence> <solution file> <time limit> [name=value...]
//
// Writes `<solution file>.<member>`. Options are those of run_ocp_slop and:
//
//   first, count, warm, shift, perturb_size   See sequence.h.
//   one_iteration=1      Solves the first member, then one iteration for each.
//   manifold=1           Treats unit quaternions as rotations.
//   perturb=<seed>       Moves the first start and every initial state.
//   trace=<path>         Writes `<path>.<member>`, a CSV file, for each.

#include <chrono>
#include <cstdio>
#include <exception>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "bench/common/repeat.h"
#include "bench/common/slop_config.h"
#include "bench/ocp/compiled_stage.h"
#include "bench/ocp/sequence.h"
#include "slop/solver/solver.h"
#include "slop/solver/trace_recorder.h"

namespace {

int Fail(const absl::Status& status) {
  std::fprintf(stderr, "%s\n", std::string(status.message()).c_str());
  return 2;
}

int Run(const bench::SolverArgs& args) {
  const absl::StatusOr<slop::SolverConfig> config = bench::MakeSlopConfig(args);
  if (!config.ok()) return Fail(config.status());
  const bool manifold = bench::Option(args, "manifold", "0") == "1";
  const bool warm = bench::Option(args, "warm", "1") == "1";
  const bool shift = bench::Option(args, "shift", "1") == "1";
  const bool one_iteration = bench::Option(args, "one_iteration", "0") == "1";
  const std::string trace_path = bench::Option(args, "trace", "");
  const auto members = bench::LoadSequence(args);

  std::optional<slop::Solver> solver;
  std::shared_ptr<bench::StageUsage> usage;
  slop::SolveResult last;
  bool has_last = false;
  const auto trace = std::make_shared<slop::TraceRecorder>();
  for (size_t i = 0; i < members.size(); ++i) {
    const bench::CompiledOcp& ocp = *members[i];
    // Everything that a program with its own model would have at hand.
    auto next_usage = std::make_shared<bench::StageUsage>();
    slop::OcpProblem problem =
        bench::MakeOcpProblem(members[i], next_usage, manifold);
    const slop::OcpProblem shape =
        bench::MakeOcpProblem(members[i], nullptr, manifold);
    Eigen::VectorXd state = problem.initial_state();
    slop::Trajectory guess = bench::MakeGuess(ocp, problem);
    if (bench::Option(args, "perturb_size", "").empty()) {
      bench::PerturbStart(args, &state);
      bench::PerturbStart(args, &guess.x);
    } else {  // Only the guess, as for the other solvers.
      guess = bench::MakePerturbedGuess(args, members[i], problem);
    }
    const bool keep =
        solver.has_value() && bench::HaveSameStructure(*members[i - 1], ocp);

    const auto start = std::chrono::steady_clock::now();
    if (keep) {
      for (int k = 0; k <= ocp.horizon(); ++k) {
        bench::UpdateStage(ocp, k, &solver->stage<slop::Stage>(k));
      }
    } else {
      absl::StatusOr<slop::Solver> created =
          slop::Solver::Create(std::move(problem), *config);
      if (!created.ok()) return Fail(created.status());
      solver = *std::move(created);
      usage = next_usage;
      if (!trace_path.empty()) solver->AddObserver(trace);
    }
    absl::Status status = solver->SetInitialState(state);
    if (!status.ok()) return Fail(status);
    if (one_iteration && has_last) {
      status = solver->SetLimits(1, args.time_limit);
      if (!status.ok()) return Fail(status);
    }
    if (warm && has_last) {
      if (shift) last.solution.ShiftHorizon();
      if (keep) {
        guess = last.solution;
      } else {
        last.solution.CopyTo(&guess);
      }
    }
    guess.state(0) = state;
    slop::SolveResult result = solver->Solve(guess);

    bench::SolutionFile solution;
    solution.solve_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    solution.claimed_status = bench::SlopClaim(result.status);
    solution.message = slop::ToString(result.status);
    solution.iterations = result.stats.iterations;
    solution.evaluation_seconds = result.stats.seconds.evaluation;
    solution.objective_evaluations = result.stats.evaluations.objective;
    solution.gradient_evaluations = result.stats.evaluations.gradient;
    solution.constraint_evaluations = result.stats.evaluations.constraints;
    solution.jacobian_evaluations = result.stats.evaluations.jacobian;
    solution.hessian_evaluations = result.stats.evaluations.hessian;
    solution.details = {
        {"new_solver", keep ? 0.0 : 1.0},
        {"warm", warm && has_last ? 1.0 : 0.0},
        {"factorizations", result.stats.factorizations},
        {"restoration", result.stats.restoration_iterations},
        {"linear_algebra", result.stats.seconds.linear_algebra}};
    bench::FlatOcp flat(members[i]);
    bench::ToFlat(flat, shape, result.solution, &solution.x, &solution.lambda,
                  &solution.z);
    const std::string suffix = "." + std::to_string(i);
    if (!bench::WriteSolutionFile(args.solution_path + suffix, solution)) {
      return 2;
    }
    if (!trace_path.empty()) {
      const absl::Status written = trace->Write(trace_path + suffix);
      if (!written.ok()) return Fail(written);
    }
    has_last = one_iteration ||
               result.status == slop::SolveStatus::kConverged ||
               result.status == slop::SolveStatus::kAcceptable;
    last = std::move(result);
  }
  return 0;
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
