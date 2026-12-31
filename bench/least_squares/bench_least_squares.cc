// Fits every NIST problem from both starting points and prints one JSON line
// per fit. bench/least_squares.py runs this and judges the answers.
//
//   bench_least_squares <nist.txt> <repeats> [option=value ...]
//
// Options are those of bench/common/talweg_config.h.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <utility>

#include "absl/status/statusor.h"
#include "bench/common/talweg_config.h"
#include "bench/least_squares/nist.h"
#include "talweg/solver/solver.h"

namespace {

int Run(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <nist.txt> <repeats> [option=value]\n",
                 argv[0]);
    return 2;
  }
  bench::SolverArgs args;
  args.time_limit = 10.0;  // Per fit.
  for (int i = 3; i < argc; ++i) {
    const std::string option = argv[i];
    const size_t equals = option.find('=');
    if (equals == std::string::npos) {
      std::fprintf(stderr, "not an option: %s\n", argv[i]);
      return 2;
    }
    args.options.emplace_back(option.substr(0, equals),
                              option.substr(equals + 1));
  }
  const absl::StatusOr<talweg::SolverConfig> config =
      bench::MakeTalwegConfig(args);
  if (!config.ok()) {
    std::fprintf(stderr, "%s\n",
                 std::string(config.status().message()).c_str());
    return 2;
  }
  const int repeats = std::max(1, std::atoi(argv[2]));
  for (const bench::NistProblem& problem : bench::LoadNistProblems(argv[1])) {
    absl::StatusOr<talweg::Solver> solver =
        talweg::Solver::Create(bench::MakeNistNlp(problem), *config);
    if (!solver.ok()) {
      std::fprintf(stderr, "%s\n",
                   std::string(solver.status().message()).c_str());
      return 2;
    }
    for (int start = 0; start < 2; ++start) {
      talweg::SolveResult result = solver->Solve(problem.starts[start]);
      double seconds = result.stats.seconds.total();
      for (int i = 1; i < repeats; ++i) {
        result = solver->Solve(problem.starts[start]);
        seconds = std::min(seconds, result.stats.seconds.total());
      }
      std::printf(
          "{\"problem\": \"%s\", \"start\": %d, \"claimed\": \"%s\", "
          "\"iterations\": %d, \"rejected\": %d, \"seconds\": %.3e, "
          "\"solution\": [",
          problem.name.c_str(), start + 1, bench::TalwegClaim(result.status),
          result.stats.iterations, result.stats.rejected_steps, seconds);
      const Eigen::VectorXd& b = result.solution.x;
      for (talweg::Index i = 0; i < b.size(); ++i) {
        std::printf("%s%.17g", i == 0 ? "" : ", ", b[i]);
      }
      std::printf("]}\n");
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 2;
  }
}
