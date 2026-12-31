// Simulates a recorded sequence with talweg in the loop. Unlike the recording,
// states follow from the controls of the solver at hand, and disturbances are
// new for every seed.
#pragma once

#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "talweg/solver/config.h"
#include "talweg/solver/results.h"

namespace bench {

struct LoopOptions {
  // mpc_arm6 or mpc_quadrotor. The contacts of mpc_go2 follow a clock that has
  // no meaning once the robot is somewhere else.
  std::string sequence;
  talweg::SolverConfig config;
  int seed = 1;
  // Size of the disturbances, relative to those of the recording.
  double disturbance = 1.0;
  // Iterations per sample after the first, or -1 to solve until converged.
  int iterations = -1;
  // Solve for the state that the model predicts, before the sample. The control
  // then comes from Solver::Feedback at the disturbed state.
  bool prepare = false;
};

struct LoopSample {
  talweg::SolveStatus status = talweg::SolveStatus::kNumericalFailure;
  int iterations = 0;
  // Between knowing the state and knowing the control.
  double delay_seconds = 0.0;
  double solve_seconds = 0.0;
  double cost = 0.0;       // Of this state and control.
  double clearance = 0.0;  // Smallest obstacle constraint; negative is inside.
};

// One sample for each member of the sequence.
absl::StatusOr<std::vector<LoopSample>> RunClosedLoop(
    const LoopOptions& options);

}  // namespace bench
