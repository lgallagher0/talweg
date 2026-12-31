// Optimal control: a pendulum with too little torque to lift itself directly
// swings up. Three methods solve the same problem.

#include <cmath>
#include <cstdio>
#include <memory>
#include <numbers>

#include "talweg/talweg.h"

talweg::OcpProblem Pendulum() {
  // The state is x = (angle, speed), the control u = (torque).
  auto pendulum = [](auto&& x, auto&& u, auto&& rate) {
    using std::sin;
    rate[0] = x[1];
    rate[1] = u[0] - 9.81 * sin(x[0]);
  };
  auto torque = [](auto&& /*x*/, auto&& u, auto&& out) { out[0] = u[0]; };
  auto upright = [](auto&& x, auto&& /*u*/, auto&& out) {
    out[0] = x[0] - std::numbers::pi;
    out[1] = x[1];
  };

  // 80 equal stages, each 0.05 s long. A residual costs half its square.
  talweg::StageBuilder swing(talweg::Euclidean(2), /*num_controls=*/1);
  swing.SetDynamics(talweg::Integrate(talweg::Autodiff(2, pendulum), 0.05));
  swing.AddResidual("effort", talweg::Autodiff(1, torque),
                    talweg::LeastSquares{.weight = 0.05});
  swing.SetControlBounds({.lower = -5.0, .upper = 5.0});

  // The last state is upright and at rest.
  talweg::StageBuilder goal(talweg::Euclidean(2), /*num_controls=*/0);
  goal.AddConstraint("upright", talweg::Autodiff(2, upright),
                     talweg::Equal(0.0));

  talweg::OcpProblem problem(/*initial_state=*/Eigen::Vector2d(0.0, 0.0));
  problem.AddStages(*swing.Build(), 80);
  problem.AddStages(*goal.Build(), 1);
  return problem;
}

bool Solve(const talweg::SolverConfig& config) {
  auto solver = talweg::Solver::Create(Pendulum(), config);
  if (!solver.ok()) {
    std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
    return false;
  }
  solver->AddObserver(std::make_shared<talweg::ProgressPrinter>());
  // The guess is rest at the initial state, without torque.
  const talweg::SolveResult result = solver->Solve(solver->MakeTrajectory());
  std::printf("first torque %.4f, angle halfway %.4f\n\n",
              result.solution.control(0)[0], result.solution.state(40)[0]);
  return result.status == talweg::SolveStatus::kConverged;
}

int main() {
  const bool interior_point = Solve(talweg::presets::InteriorPoint());
  const bool proximal = Solve(talweg::presets::ProximalAl());
  const bool sqp = Solve(talweg::presets::FilterSqp());
  return interior_point && proximal && sqp ? 0 : 1;
}
