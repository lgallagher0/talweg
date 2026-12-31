#include <cstdio>

#include "talweg/talweg.h"

int main() {
  // A pendulum. The state x is its angle and speed, the control u a torque.
  auto rate = [](auto&& x, auto&& u, auto&& dx) {
    dx[0] = x[1];
    dx[1] = u[0] - 9.81 * sin(x[0]);
  };
  auto torque = [](auto&&, auto&& u, auto&& out) { out[0] = u[0]; };

  talweg::Phase swing(talweg::Euclidean(2), /*num_controls=*/1);
  swing.SetRate(talweg::Autodiff(2, rate));
  swing.AddResidual("torque", talweg::Autodiff(1, torque));
  swing.SetControlBounds({.lower = -5.0, .upper = 5.0});
  talweg::StageBuilder goal(talweg::Euclidean(2), /*num_controls=*/0);
  goal.SetStateBounds(talweg::Equal(Eigen::Vector2d(M_PI, 0.0)));

  talweg::OcpProblem problem(/*initial_state=*/Eigen::Vector2d(0.0, 0.0));
  swing.AddStages({.intervals = 50, .duration = 4.0, .steps = 2}, &problem);
  problem.AddStage(goal.Build());

  auto solver = talweg::Solver::Create(std::move(problem),
                                       talweg::presets::InteriorPoint());
  solver->AddObserver(std::make_shared<talweg::ProgressPrinter>());
  auto result = solver->Solve(solver->MakeTrajectory());
  std::printf("after 2 s: %.3f rad\n", result.solution.state(25)[0]);
}
