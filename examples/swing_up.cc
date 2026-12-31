// Optimal control: a pendulum with too little torque to lift itself directly
// swings up. Three methods solve the same problem.

#include <cmath>
#include <cstdio>
#include <memory>
#include <numbers>

#include "slop/slop.h"

slop::OcpProblem Pendulum() {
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
  slop::StageBuilder swing(slop::Euclidean(2), /*num_controls=*/1);
  swing.SetDynamics(slop::Integrate(slop::Autodiff(2, pendulum), 0.05));
  swing.AddResidual("effort", slop::Autodiff(1, torque),
                    slop::LeastSquares{.weight = 0.05});
  swing.SetControlBounds({.lower = -5.0, .upper = 5.0});

  // The last state is upright and at rest.
  slop::StageBuilder goal(slop::Euclidean(2), /*num_controls=*/0);
  goal.AddConstraint("upright", slop::Autodiff(2, upright), slop::Equal(0.0));

  slop::OcpProblem problem(/*initial_state=*/Eigen::Vector2d(0.0, 0.0));
  problem.AddStages(*swing.Build(), 80);
  problem.AddStages(*goal.Build(), 1);
  return problem;
}

bool Solve(const slop::SolverConfig& config) {
  auto solver = slop::Solver::Create(Pendulum(), config);
  if (!solver.ok()) {
    std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
    return false;
  }
  solver->AddObserver(std::make_shared<slop::ProgressPrinter>());
  // The guess is rest at the initial state, without torque.
  const slop::SolveResult result = solver->Solve(solver->MakeTrajectory());
  std::printf("first torque %.4f, angle halfway %.4f\n\n",
              result.solution.control(0)[0], result.solution.state(40)[0]);
  return result.status == slop::SolveStatus::kConverged;
}

int main() {
  const bool interior_point = Solve(slop::presets::InteriorPoint());
  const bool proximal = Solve(slop::presets::ProximalAl());
  const bool sqp = Solve(slop::presets::FilterSqp());
  return interior_point && proximal && sqp ? 0 : 1;
}
