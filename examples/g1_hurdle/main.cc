// A Unitree G1 jumps over a hurdle. Pinocchio computes its motion, and the
// solver chooses the torques.
//
//   example_g1_hurdle [longest interval, ms] [steps] [solution.txt]
//
// By default torques change every 40 ms or sooner, and the motion is computed
// and checked every 10 ms. The file gets a row for each stage, with the state
// and then the torques.

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>

#include "problem.h"

int main(int argc, char** argv) {
  const double longest = argc > 1 ? std::atof(argv[1]) / 1000.0 : 0.04;
  const int steps = argc > 2 ? std::atoi(argv[2]) : 4;
  g1::Program program = g1::MakeProgram(
      std::make_shared<const g1::Robot>(),
      std::make_shared<const g1::Reference>(G1_MOTION), longest, steps);

  slop::SolverConfig config = slop::presets::InteriorPoint();
  // Exact second derivatives would need differences of Pinocchio's first ones.
  config.curvature = slop::GaussNewton{};
  // Steps are then less exact, and solving closely for each weight of the
  // barrier takes 278 iterations instead of 92. So do that only for the last.
  std::get<slop::Barrier>(config.inequalities).subproblem_tolerance = 1000.0;
  config.max_iterations = 400;  // For grids without inner steps.
  config.threads = 4;
  auto solver = slop::Solver::Create(std::move(program.problem), config);
  if (!solver.ok()) {
    std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
    return 1;
  }
  solver->AddObserver(std::make_shared<slop::ProgressPrinter>());
  const slop::SolveResult result = solver->Solve(program.guess);
  if (argc > 3) {
    std::ofstream file(argv[3]);
    file.precision(17);
    for (slop::Index k = 0; k < result.solution.num_stages(); ++k) {
      file << result.solution.state(k).transpose() << " "
           << result.solution.control(k).transpose() << "\n";
    }
  }
  return result.status == slop::SolveStatus::kConverged ? 0 : 1;
}
