// Solves a control problem through Riccati and through sparse LDL, and compares
// the two.
//
//   compare_ocp_riccati <problem> [name=value ...]
//
// With `repeat=<n>`, solves n times through Riccati only, and prints where the
// fastest solve spent its time instead, in microseconds per iteration. Also
// prints what creating a solver and its first solve take.
//
// Options are those of run_ocp_talweg. Prints one JSON object:
//   iterations       of both solves
//   same_iterates    how many iterates agree to 1e-6, from the first on.
//                    Roundoff grows along a solve of a nonconvex problem, so
//                    late iterates may differ.
//   largest_until    their largest difference
//   end_difference   between the two answers
//   systems          KKT systems met by the Riccati solve. Each is also
//                    factored and solved by both methods on its own:
//   status_differs   how often one of them is usable and the other is not
//   worst_step       largest relative difference of dx, where both are accurate
//   inaccurate       systems that Riccati and LDL could not solve accurately

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "bench/common/talweg_config.h"
#include "bench/nlp/solver_args.h"
#include "bench/ocp/compiled_stage.h"
#include "talweg/linalg/backends.h"
#include "talweg/riccati/riccati.h"
#include "talweg/solver/solver.h"

namespace {

using talweg::FactorStatus;
using talweg::Interest;

double Difference(const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
  return (a - b).lpNorm<Eigen::Infinity>() /
         (1.0 + a.lpNorm<Eigen::Infinity>());
}

struct Iterates final : talweg::Observer {
  std::vector<Eigen::VectorXd> x;
  talweg::Action OnIteration(const talweg::IterationView& view) override {
    x.push_back(*view.x);
    return talweg::Action::kContinue;
  }
};

struct Systems final : talweg::Observer {
  Interest interest() const override { return Interest::kSubproblems; }

  void OnSubproblem(const talweg::SubproblemView& view) override {
    if (view.kkt == nullptr) return;
    const talweg::KktSystem& system = *view.kkt;
    if (ldl == nullptr) {
      ldl = *talweg::MakeLdl(talweg::LdlBackend::kMumps);
      riccati = talweg::MakeRiccati();
      if (!ldl->Analyze(system).ok() || !riccati->Analyze(system).ok()) {
        std::fprintf(stderr, "cannot analyze\n");
        std::exit(2);
      }
    }
    ++count;
    const bool a = riccati->Factor(system).status == FactorStatus::kOk;
    const bool b = ldl->Factor(system).status == FactorStatus::kOk;
    if (a != b) ++status_differs;
    if (!a || !b) return;
    Eigen::MatrixXd first(view.rhs->size(), 1);
    Eigen::MatrixXd second(view.rhs->size(), 1);
    const bool good_a = riccati->Solve(*view.rhs, first).accurate;
    const bool good_b = ldl->Solve(*view.rhs, second).accurate;
    inaccurate_riccati += !good_a;
    inaccurate_ldl += !good_b;
    if (!good_a || !good_b) return;
    const talweg::Index n = system.num_steps();
    const double difference =
        Difference(first.col(0).head(n), second.col(0).head(n));
    if (difference > worst) {
      worst = difference;
      worst_iteration = view.iteration;
    }
  }

  std::unique_ptr<talweg::KktSolver> riccati, ldl;
  int count = 0;
  int status_differs = 0;
  int inaccurate_riccati = 0;
  int inaccurate_ldl = 0;
  double worst = 0.0;
  int worst_iteration = 0;
};

int Time(const bench::SolverArgs& args, int repeat) {
  const auto ocp = bench::CompiledOcp::LoadById(args.problem);
  const auto config = bench::MakeTalwegConfig(args);
  if (!config.ok()) return 2;
  using Clock = std::chrono::steady_clock;
  const auto milliseconds = [](Clock::time_point since) {
    return std::chrono::duration<double, std::milli>(Clock::now() - since)
        .count();
  };
  // The first solve touches all memory for the first time.
  double create = talweg::kInfinity;
  double first = talweg::kInfinity;
  absl::StatusOr<talweg::Solver> solver = absl::UnknownError("");
  talweg::Trajectory guess;
  for (int i = 0; i < std::min(repeat, 10); ++i) {
    talweg::OcpProblem problem = bench::MakeOcpProblem(ocp);
    guess = bench::MakeGuess(*ocp, problem);
    solver = absl::UnknownError("");
    auto start = Clock::now();
    solver = talweg::Solver::Create(std::move(problem), *config);
    create = std::min(create, milliseconds(start));
    if (!solver.ok()) return 2;
    start = Clock::now();
    solver->Solve(guess);
    first = std::min(first, milliseconds(start));
  }
  talweg::SolveResult best;
  for (int i = 0; i < repeat; ++i) {
    talweg::SolveResult result = solver->Solve(guess);
    if (i == 0 || result.stats.seconds.total() < best.stats.seconds.total()) {
      best = std::move(result);
    }
  }
  const talweg::Timings& t = best.stats.seconds;
  const int iterations = std::max(1, best.stats.iterations);
  const double each = 1e6 / iterations;
  std::printf(
      "{\"problem\": \"%s\", \"status\": \"%s\", \"iterations\": %d, "
      "\"factorizations\": %d, \"solves\": %d, "
      "\"create_ms\": %.3f, \"first_solve_ms\": %.3f, \"total_ms\": %.3f, "
      "\"us_per_iteration\": {\"riccati\": %.1f, "
      "\"evaluation\": %.1f, \"other\": %.1f, \"setup\": %.1f}}\n",
      args.problem.c_str(), std::string(talweg::ToString(best.status)).c_str(),
      iterations, best.stats.factorizations, best.stats.linear_solves, create,
      first, 1e3 * t.total(), each * t.linear_algebra, each * t.evaluation,
      each * t.other, each * t.setup);
  return 0;
}

int Run(const bench::SolverArgs& args) {
  const auto ocp = bench::CompiledOcp::LoadById(args.problem);
  auto config = bench::MakeTalwegConfig(args);
  if (!config.ok()) {
    std::fprintf(stderr, "%s\n", config.status().ToString().c_str());
    return 2;
  }
  Iterates iterates[2];
  talweg::SolveResult results[2];
  Systems systems;
  for (int i = 0; i < 2; ++i) {
    if (i == 0) {
      if (!std::holds_alternative<talweg::Riccati>(config->subproblem)) {
        config->subproblem = talweg::Riccati{};
      }
    } else {
      config->subproblem = talweg::Ldl{talweg::LdlBackend::kMumps};
    }
    talweg::OcpProblem problem = bench::MakeOcpProblem(ocp);
    const talweg::Trajectory guess = bench::MakeGuess(*ocp, problem);
    auto solver = talweg::Solver::Create(std::move(problem), *config);
    if (!solver.ok()) {
      std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
      return 2;
    }
    // Not owned.
    solver->AddObserver({std::shared_ptr<void>(), &iterates[i]});
    if (i == 0) solver->AddObserver({std::shared_ptr<void>(), &systems});
    results[i] = solver->Solve(guess);
  }
  size_t same = 0;
  double largest = 0.0;
  const size_t both = std::min(iterates[0].x.size(), iterates[1].x.size());
  for (; same < both; ++same) {
    const double d = Difference(iterates[0].x[same], iterates[1].x[same]);
    if (!(d <= 1e-6)) break;
    largest = std::max(largest, d);
  }
  std::printf(
      "{\"problem\": \"%s\", \"status\": [\"%s\", \"%s\"], \"iterations\": "
      "[%d, %d], \"same_iterates\": %zu, \"largest_until\": %.1e, "
      "\"end_difference\": %.1e, \"objective\": [%.8g, %.8g], \"systems\": "
      "%d, \"status_differs\": %d, \"worst_step\": %.1e, \"worst_iteration\": "
      "%d, \"inaccurate\": [%d, %d]}\n",
      args.problem.c_str(),
      std::string(talweg::ToString(results[0].status)).c_str(),
      std::string(talweg::ToString(results[1].status)).c_str(),
      results[0].stats.iterations, results[1].stats.iterations, same, largest,
      Difference(results[0].solution.x, results[1].solution.x),
      results[0].objective, results[1].objective, systems.count,
      systems.status_differs, systems.worst, systems.worst_iteration,
      systems.inaccurate_riccati, systems.inaccurate_ldl);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  bench::SolverArgs args;
  if (argc < 2) return 2;
  args.problem = argv[1];
  args.time_limit = 60.0;
  int repeat = 0;
  for (int i = 2; i < argc; ++i) {
    const std::string option = argv[i];
    const size_t equals = option.find('=');
    if (equals == std::string::npos) return 2;
    if (option.starts_with("repeat=")) {
      repeat = std::stoi(option.substr(equals + 1));
      continue;
    }
    args.options.push_back(
        {option.substr(0, equals), option.substr(equals + 1)});
  }
  try {
    return repeat > 0 ? Time(args, repeat) : Run(args);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 2;
  }
}
