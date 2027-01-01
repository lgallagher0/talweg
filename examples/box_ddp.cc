#include <cstdio>

#include "box_problems.h"

int main() {
  auto config = slop::presets::Ddp();
  config.step = slop::NonlinearRollout{.box_controls = true};
  for (bool mixed : {false, true}) {
    auto solver = slop::Solver::Create(box_examples::Lane(mixed), config);
    if (!solver.ok()) {
      std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
      return 1;
    }
    auto result = solver->Solve(solver->MakeTrajectory());
    std::printf(
        "Lane change%s, %s after %d steps, first yaw rate %.3f rad/s and "
        "acceleration %.3f m/s²\n",
        mixed ? " with comfort limits" : "", slop::ToString(result.status),
        result.stats.iterations, result.solution.control(0)[0],
        result.solution.control(0)[1]);
    if (result.status != slop::SolveStatus::kConverged) return 1;
  }
}
