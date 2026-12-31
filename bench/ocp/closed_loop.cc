#include "bench/ocp/closed_loop.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <optional>
#include <random>
#include <utility>

#include "bench/ocp/compiled_stage.h"
#include "talweg/solver/solver.h"

namespace bench {
namespace {

using Clock = std::chrono::steady_clock;

double SecondsSince(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

// Velocities `first` to `first + count` get noise, and a bump now and then.
struct Disturbance {
  int first = 0;
  int count = 0;
  double noise = 0.0;
  double bump = 0.0;
};

// As in problems/mpc.py.
struct Loop {
  int length = 0;
  std::vector<Disturbance> disturbances;
  int bump_period = 0;
  int quaternion = -1;  // Its first coordinate, or -1.
};

absl::StatusOr<Loop> FindLoop(const std::string& sequence) {
  if (sequence == "mpc_arm6") {
    return Loop{
        .length = 40, .disturbances = {{6, 6, 0.01, 0.4}}, .bump_period = 10};
  }
  if (sequence == "mpc_quadrotor") {
    return Loop{.length = 60,
                .disturbances = {{7, 3, 0.02, 0.8}, {10, 3, 0.05, 1.5}},
                .bump_period = 12,
                .quaternion = 3};
  }
  return absl::InvalidArgumentError("There is no closed loop for " + sequence);
}

}  // namespace

absl::StatusOr<std::vector<LoopSample>> RunClosedLoop(
    const LoopOptions& options) {
  const absl::StatusOr<Loop> loop = FindLoop(options.sequence);
  if (!loop.ok()) return loop.status();
  // Members differ in their initial state and guess, not in their stages: the
  // time that the arm's target depends on is a state.
  const auto ocp = CompiledOcp::LoadById(options.sequence + "@0");
  StageFunctions stage = ocp->stage(0);
  const int nu = stage.num_controls;
  const OcpProblemData& data = ocp->data();

  talweg::OcpProblem problem = MakeOcpProblem(ocp, nullptr, false);
  Eigen::VectorXd state = problem.initial_state();
  talweg::SolveResult result;
  result.solution = MakeGuess(*ocp, problem);
  absl::StatusOr<talweg::Solver> solver =
      talweg::Solver::Create(std::move(problem), options.config);
  if (!solver.ok()) return solver.status();
  const double max_seconds = options.config.max_seconds;

  std::mt19937 random(options.seed);
  std::normal_distribution<double> normal;
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  std::vector<LoopSample> samples;
  Eigen::VectorXd control(nu), predicted = state;
  std::vector<double> residuals(stage.num_residuals);
  std::vector<double> constraints(stage.num_constraints);
  const auto solve = [&](const Eigen::VectorXd& from, LoopSample* sample) {
    const absl::Status status = solver->SetInitialState(from);
    if (!status.ok()) return status;
    const Clock::time_point start = Clock::now();
    solver->Solve(result.solution, &result);
    sample->solve_seconds = SecondsSince(start);
    sample->status = result.status;
    sample->iterations = result.stats.iterations;
    return absl::OkStatus();
  };
  for (int i = 0; i < loop->length; ++i) {
    LoopSample sample;
    if (options.prepare) {
      const absl::Status status = solve(predicted, &sample);
      if (!status.ok()) return status;
    }
    const Clock::time_point measured = Clock::now();
    if (!options.prepare) {
      const absl::Status status = solve(state, &sample);
      if (!status.ok()) return status;
    }
    absl::Status status = solver->Feedback(result, 0, state, control);
    if (!status.ok()) return status;
    sample.delay_seconds = SecondsSince(measured);

    const double* p = data.p_guess;
    if (!stage.residuals(0, state.data(), control.data(), p, nullptr,
                         residuals.data()) ||
        !stage.constraints(0, state.data(), control.data(), p, nullptr,
                           constraints.data()) ||
        !stage.dynamics(0, state.data(), control.data(), p, nullptr,
                        predicted.data())) {
      return absl::InternalError("The model cannot be evaluated");
    }
    for (const double r : residuals) sample.cost += 0.5 * r * r;
    if (stage.has_cost) {
      double cost = 0.0;
      stage.cost(0, state.data(), control.data(), p, nullptr, &cost);
      sample.cost += cost;
    }
    sample.clearance =
        constraints.empty()
            ? 0.0
            : *std::min_element(constraints.begin(), constraints.end());
    samples.push_back(sample);

    if (loop->quaternion >= 0) {
      predicted.segment(loop->quaternion, 4).normalize();
    }
    state = predicted;
    for (const Disturbance& d : loop->disturbances) {
      for (int j = d.first; j < d.first + d.count; ++j) {
        state[j] += options.disturbance * d.noise * normal(random);
        if (i % loop->bump_period == loop->bump_period / 2) {
          state[j] += options.disturbance * d.bump * uniform(random);
        }
      }
    }
    if (i == 0 && options.iterations >= 0) {
      status = solver->SetLimits(options.iterations, max_seconds);
      if (!status.ok()) return status;
    }
    result.solution.ShiftHorizon();
  }
  return samples;
}

}  // namespace bench
