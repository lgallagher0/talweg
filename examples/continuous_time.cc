// Optimal control in continuous time: a pendulum swings up without turning too
// fast. The equation of motion, the cost per second and the limit are given
// once. A grid then says where the solver may change the torque, and how finely
// the motion between those moments is computed and checked.

#include <cstdio>
#include <numbers>
#include <utility>

#include "talweg/talweg.h"

bool Solve(const char* name, const talweg::Grid& grid) {
  // The state is x = (angle, speed), the control u = (torque).
  auto pendulum = [](auto&& x, auto&& u, auto&& rate) {
    using std::sin;
    rate[0] = x[1];
    rate[1] = u[0] - 9.81 * sin(x[0]);
  };
  auto torque = [](auto&& /*x*/, auto&& u, auto&& out) { out[0] = u[0]; };

  talweg::Phase swing(talweg::Euclidean(2), /*num_controls=*/1);
  swing.SetRate(talweg::Autodiff(2, pendulum));
  swing.AddResidual("effort", talweg::Autodiff(1, torque));
  // Only the speed is limited.
  const Eigen::Vector2d limit(talweg::kInfinity, 5.0);
  swing.SetStateBounds({.lower = -limit, .upper = limit});
  swing.SetControlBounds({.lower = -5.0, .upper = 5.0});

  // The last state is upright and at rest.
  talweg::StageBuilder goal(talweg::Euclidean(2), /*num_controls=*/0);
  goal.SetStateBounds(talweg::Equal(Eigen::Vector2d(std::numbers::pi, 0.0)));

  talweg::OcpProblem problem(/*initial_state=*/Eigen::Vector2d(0.0, 0.0));
  swing.AddStages(grid, &problem);
  problem.AddStage(goal.Build());

  auto solver = talweg::Solver::Create(std::move(problem),
                                       talweg::presets::InteriorPoint());
  if (!solver.ok()) {
    std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
    return false;
  }
  const talweg::SolveResult result = solver->Solve(solver->MakeTrajectory());
  std::printf("%-34s %s, %3d iterations, objective %.4f\n", name,
              talweg::ToString(result.status),
              static_cast<int>(result.stats.iterations), result.objective);
  return result.status == talweg::SolveStatus::kConverged;
}

int main() {
  bool ok = true;
  ok &= Solve("80 torques, 1 step each", {.intervals = 80, .duration = 4.0});
  ok &= Solve("20 torques, 4 steps each",
              {.intervals = 20, .duration = 4.0, .steps = 4});
  ok &= Solve(
      "20 torques, 1 step of Radau's",
      {.intervals = 20, .duration = 4.0, .scheme = talweg::Scheme::kRadau5});
  return ok ? 0 : 1;
}
