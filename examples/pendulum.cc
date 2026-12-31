#include <cstdio>

#include "slop/slop.h"

int main() {
  // A pendulum. The state x is its angle and speed, the control u a torque.
  auto rate = [](auto&& x, auto&& u, auto&& dx) {
    dx[0] = x[1];
    dx[1] = u[0] - 9.81 * sin(x[0]);
  };
  auto torque = [](auto&&, auto&& u, auto&& out) { out[0] = u[0]; };

  slop::Phase swing(slop::Euclidean(2), /*num_controls=*/1);
  swing.SetRate(slop::Autodiff(2, rate));
  swing.AddResidual("torque", slop::Autodiff(1, torque));
  swing.SetControlBounds({.lower = -5.0, .upper = 5.0});
  slop::StageBuilder goal(slop::Euclidean(2), /*num_controls=*/0);
  goal.SetStateBounds(slop::Equal(Eigen::Vector2d(M_PI, 0.0)));

  slop::OcpProblem problem(/*initial_state=*/Eigen::Vector2d(0.0, 0.0));
  swing.AddStages({.intervals = 50, .duration = 4.0, .steps = 2}, &problem);
  problem.AddStage(goal.Build());

  auto solver =
      slop::Solver::Create(std::move(problem), slop::presets::InteriorPoint());
  solver->AddObserver(std::make_shared<slop::ProgressPrinter>());
  auto result = solver->Solve(solver->MakeTrajectory());
  std::printf("after 2 s: %.3f rad\n", result.solution.state(25)[0]);
}
