// Model predictive control: at every sample, measure the state, plan 2 s ahead
// from the last plan, and apply the first control. A cart moves to 1 m.

#include <cmath>
#include <cstdio>
#include <memory>

#include "talweg/talweg.h"

constexpr double kSample = 0.1;

talweg::OcpProblem Cart() {
  auto cart = [](auto&& x, auto&& u, auto&& rate) {
    rate[0] = x[1];
    rate[1] = u[0] - 0.2 * x[1] * x[1];
  };
  auto error = [](auto&& x, auto&& /*u*/, auto&& out) {
    out[0] = x[0] - 1.0;
    out[1] = 0.3 * x[1];
  };
  auto effort = [](auto&& /*x*/, auto&& u, auto&& out) { out[0] = 0.1 * u[0]; };

  talweg::StageBuilder move(talweg::Euclidean(2), /*num_controls=*/1);
  move.SetDynamics(talweg::Integrate(talweg::Autodiff(2, cart), kSample));
  move.AddResidual("error", talweg::Autodiff(2, error));
  move.AddResidual("effort", talweg::Autodiff(1, effort));
  move.SetControlBounds({.lower = -1.0, .upper = 1.0});
  talweg::StageBuilder last(talweg::Euclidean(2), /*num_controls=*/0);
  last.AddResidual("error", talweg::Autodiff(2, error),
                   talweg::LeastSquares{.weight = 10.0});

  talweg::OcpProblem problem(Eigen::Vector2d(0.0, 0.0));
  problem.AddStages(*move.Build(), 20);
  problem.AddStages(*last.Build(), 1);
  return problem;
}

int main() {
  auto solver =
      talweg::Solver::Create(Cart(), talweg::presets::InteriorPoint());
  if (!solver.ok()) {
    std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
    return 1;
  }
  talweg::SolveResult plan;
  plan.solution = solver->MakeTrajectory();
  // Prints the first solve only.
  const auto printer = std::make_shared<talweg::ProgressPrinter>();
  solver->AddObserver(printer);

  Eigen::Vector2d state(0.0, 0.0);  // Of the real cart.
  for (int k = 0; k < 40; ++k) {
    if (const absl::Status status = solver->SetInitialState(state);
        !status.ok()) {
      std::fprintf(stderr, "%s\n", status.ToString().c_str());
      return 1;
    }
    // The last plan, multipliers included, is the guess. Its memory is reused.
    solver->Solve(plan.solution, &plan);
    if (plan.status != talweg::SolveStatus::kConverged &&
        plan.status != talweg::SolveStatus::kAcceptable) {
      // A real controller would go on with the previous plan, or brake.
      std::fprintf(stderr, "%s\n", talweg::ToString(plan.status));
      return 1;
    }
    if (k == 0) {
      solver->RemoveObserver(printer.get());
      std::printf("\n  time  position   control  iterations\n");
    }
    const double control = plan.solution.control(0)[0];
    std::printf("%6.1f %9.4f %9.4f %11d\n", k * kSample, state[0], control,
                plan.stats.iterations);

    // The real cart has more drag than the model.
    state[0] += kSample * state[1];
    state[1] += kSample * (control - 0.3 * state[1] * state[1]);
    // Every stage of the plan moves one step earlier.
    plan.solution.ShiftHorizon();
  }
  return std::abs(state[0] - 1.0) < 0.02 ? 0 : 1;
}
