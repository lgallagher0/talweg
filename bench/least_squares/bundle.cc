// Solves bundle adjustments and pose graphs with Ceres and slop, from the
// same cost functions, and writes one JSON line per solve. Run by
// ../bundle.py: bench_bundle <small|medium|large|scale> <seeds>
// <plain|robust|constrained|bent> <threads> [text]. With a text, only slop
// runs, on problems with that in their name. The scale is a number of cameras,
// in 20s on a street and in 10s on a ring: 1, 5 and 25 for the names.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bench/common/instructions.h"
#include "bench/common/repeat.h"
#include "ceres/solver.h"
#include "slop/ceres/ceres.h"
#include "slop/ceres/synthetic_test_util.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace {

using namespace slop;  // NOLINT

constexpr int kMaxIterations = 300;
int num_threads = 1;
std::string only;

// Of one solve. Zero where the system does not count them.
struct Counter {
  int64_t instructions = bench::Instructions();
  int64_t cycles = bench::Cycles();
  std::string Text() const {
    return "\"instructions\": " +
           std::to_string(bench::Instructions() - instructions) +
           ", \"cycles\": " + std::to_string(bench::Cycles() - cycles) + ", ";
  }
};

struct Point {
  int attempts;  // Steps tried so far, accepted or not.
  double cost;
  double seconds;  // Since the start of the solve.
};

void Print(const std::string& problem, const char* solver, const char* status,
           double cost, double violation, int accepted, int attempts,
           double seconds, const std::vector<Point>& trace,
           const std::string& extra) {
  std::printf(
      "{\"problem\": \"%s\", \"solver\": \"%s\", \"status\": \"%s\", "
      "\"cost\": %.15g, \"violation\": %.3g, \"accepted\": %d, "
      "\"attempts\": %d, \"seconds\": %.6g, %s\"trace\": [",
      problem.c_str(), solver, status, cost, violation, accepted, attempts,
      seconds, extra.c_str());
  for (size_t i = 0; i < trace.size(); ++i) {
    std::printf("%s[%d, %.15g, %.6g]", i > 0 ? ", " : "", trace[i].attempts,
                trace[i].cost, trace[i].seconds);
  }
  std::printf("]}\n");
  std::fflush(stdout);
}

void RunCeres(SyntheticProblem& problem, ceres::LinearSolverType type) {
  if (!only.empty()) return;
  problem.Restore();
  ceres::Solver::Options options;
  options.linear_solver_type = type;
  options.max_num_iterations = kMaxIterations;
  // Far enough that the final cost is right to more digits than we compare.
  options.function_tolerance = 1e-14;
  options.gradient_tolerance = 1e-10;
  options.parameter_tolerance = 1e-14;
  options.num_threads = num_threads;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  const Counter counter;
  ceres::Solve(options, problem.problem.get(), &summary);
  const std::string counts = counter.Text();
  std::vector<Point> trace;
  int attempts = 0, accepted = 0;
  for (const ceres::IterationSummary& it : summary.iterations) {
    if (it.iteration > 0) {
      ++attempts;
      if (it.step_is_successful) ++accepted;
    }
    // Without the preprocessing, like minimizer_time_in_seconds.
    trace.push_back(
        {attempts, it.cost,
         it.cumulative_time_in_seconds - summary.preprocessor_time_in_seconds});
  }
  char extra[200];
  std::snprintf(extra, sizeof(extra),
                "\"evaluation_seconds\": %.6g, \"linear_seconds\": %.6g, ",
                summary.jacobian_evaluation_time_in_seconds +
                    summary.residual_evaluation_time_in_seconds,
                summary.linear_solver_time_in_seconds);
  Print(problem.name, "ceres",
        summary.termination_type == ceres::CONVERGENCE ? "converged"
                                                       : "not converged",
        summary.final_cost, 0.0, accepted, attempts,
        summary.minimizer_time_in_seconds, trace, extra + counts);
  problem.Restore();
}

class Trace : public Observer {
 public:
  Action OnIteration(const IterationView& view) override {
    attempts_ += view.iteration > 0 ? std::max(1, view.trials) : 0;
    points.push_back({attempts_, view.objective, view.seconds});
    return Action::kContinue;
  }
  std::vector<Point> points;

 private:
  int attempts_ = 0;
};

void RunSlop(const SyntheticProblem& problem, const char* name,
             SolverConfig config,
             const std::function<void(const CeresImport&, NlpBuilder*)>&
                 add_constraints) {
  if (problem.name.find(only) == std::string::npos) return;
  NlpBuilder builder;
  auto import = CeresImport::Add(*problem.problem, &builder);
  if (!import.ok()) {
    std::fprintf(stderr, "%s\n", import.status().ToString().c_str());
    std::exit(1);
  }
  if (add_constraints) add_constraints(*import, &builder);
  config.max_iterations = kMaxIterations;
  config.threads = num_threads;
  auto solver = Solver::Create(builder.Build(), config);
  if (!solver.ok()) {
    std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
    std::exit(1);
  }
  auto trace = std::make_shared<Trace>();
  solver->AddObserver(trace);
  const Eigen::VectorXd guess = import->Load();
  while (!only.empty() && bench::Repeat()) solver->Solve(guess);
  trace->points.clear();
  const Counter counter;
  const SolveResult r = solver->Solve(guess);
  const std::string counts = counter.Text();
  const Timings& t = r.stats.seconds;
  char extra[200];
  std::snprintf(extra, sizeof(extra),
                "\"evaluation_seconds\": %.6g, \"linear_seconds\": %.6g, "
                "\"outer\": %d, ",
                t.evaluation, t.total() - t.evaluation,
                r.stats.outer_iterations);
  Print(problem.name, name, ToString(r.status), r.objective, r.residuals.primal,
        r.stats.iterations, r.stats.iterations + r.stats.rejected_steps,
        t.total(), trace->points, extra + counts);
}

SyntheticProblem Named(SyntheticProblem problem, const char* loss,
                       unsigned seed) {
  problem.name += std::string(loss) + "#" + std::to_string(seed);
  return problem;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5 && argc != 6) return 2;
  const std::string size = argv[1];
  const int seeds = std::atoi(argv[2]);
  const std::string kind = argv[3];
  num_threads = std::atoi(argv[4]);
  if (argc == 6) only = argv[5];
  const bool constrained = kind == "constrained" || kind == "bent";
  const ConstraintKind constraints =
      kind == "bent" ? ConstraintKind::kBent : ConstraintKind::kTrue;
  const int scale = size == "small"    ? 1
                    : size == "medium" ? 5
                    : size == "large"  ? 25
                                       : std::max(1, std::atoi(argv[1]));
  std::vector<std::pair<RobustLoss, const char*>> losses;
  if (kind == "robust") {
    losses = {{RobustLoss::kHuber, "/huber"}, {RobustLoss::kCauchy, "/cauchy"}};
  } else {
    losses = {{RobustLoss::kNone, ""}};
  }
  for (unsigned seed = 1; seed <= static_cast<unsigned>(seeds); ++seed) {
    for (const auto& [loss, suffix] : losses) {
      const double outliers = loss == RobustLoss::kNone ? 0.0 : 0.05;
      for (const bool street : {true, false}) {
        SyntheticProblem s =
            Named(MakeBundle({.num_cameras = (street ? 20 : 10) * scale,
                              .num_points = (street ? 800 : 300) * scale,
                              .street = street,
                              .outlier_share = outliers,
                              .loss = loss,
                              .seed = seed}),
                  suffix, seed);
        if (!constrained) {
          RunCeres(s, scale == 1 || !street ? ceres::DENSE_SCHUR
                                            : ceres::SPARSE_SCHUR);
          RunSlop(s, "slop", presets::LevenbergMarquardt(), nullptr);
          continue;
        }
        const auto add = [&](const CeresImport& import, NlpBuilder* builder) {
          AddBundleConstraints(s, import, constraints, 20 * scale, 50 * scale,
                               builder);
        };
        SolverConfig config = presets::LevenbergMarquardt();
        RunSlop(s, "slop", config, add);
        config.equalities = Exact{};
        RunSlop(s, "slop-exact", config, add);
      }
      for (const bool three_d : {false, true}) {
        SyntheticProblem s =
            Named(MakePoseGraph({.num_poses = 400 * scale,
                                 .three_d = three_d,
                                 .outlier_share = 2.0 * outliers,
                                 .loss = loss,
                                 .seed = seed}),
                  suffix, seed);
        if (!constrained) {
          RunCeres(s, ceres::SPARSE_NORMAL_CHOLESKY);
          RunSlop(s, "slop", presets::LevenbergMarquardt(), nullptr);
          continue;
        }
        const auto add = [&](const CeresImport& import, NlpBuilder* builder) {
          AddPoseGraphConstraints(s, import, constraints, builder);
        };
        SolverConfig config = presets::LevenbergMarquardt();
        RunSlop(s, "slop", config, add);
        config.equalities = Exact{};
        RunSlop(s, "slop-exact", config, add);
      }
    }
  }
}
