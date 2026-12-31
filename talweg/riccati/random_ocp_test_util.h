#pragma once

#include <memory>
#include <random>
#include <vector>

#include "talweg/linalg/kkt.h"

namespace talweg::riccati {

// What to put in a random linear system with the layout of a control problem.
// Everything beyond a plain linear-quadratic problem is off by default.
struct RandomOcpOptions {
  int num_stages = 5;  // Including the last one.
  int max_states = 4;
  int max_controls = 3;
  // All stages have the largest sizes. Otherwise each draws its own, from 1
  // state and 0 controls on.
  bool uniform = false;
  int max_constraints = 0;
  int max_parameters = 0;

  // Kinds that stage rows are drawn from.
  std::vector<RowKind> row_kinds = {RowKind::kRegularized};
  // Exact rows involve only the state with this probability.
  double state_only = 0.0;
  // Chance that a dynamics row is regularized.
  double regularized_dynamics = 0.0;
  // Chance that a stage touches no parameters.
  double skip_parameters = 0.3;
  double pinned = 0.0;
  // -1: every first state is fixed. Otherwise the chance that an entry is.
  double fixed_initial = -1.0;

  enum class NextState { kMinusIdentity, kDiagonal, kGeneral };
  NextState next_state = NextState::kMinusIdentity;

  // Added to every eigenvalue of the stage Hessians, which are otherwise
  // positive semidefinite.
  double min_curvature = 0.1;
  // Spread of D, as a power of ten on both sides of 1.
  double d_spread = 2.0;
  bool with_hessian = true;
  // Chance that an entry of the stage Jacobians is zero, except for one in each
  // constraint.
  double zeros = 0.0;
};

// Owns the matrices that `system` points to. Not movable for that reason.
struct RandomOcp {
  RandomOcp(const RandomOcpOptions& options, unsigned seed);
  RandomOcp(const RandomOcp&) = delete;
  RandomOcp& operator=(const RandomOcp&) = delete;

  Eigen::MatrixXd RandomMatrix(Index rows, Index cols);
  double Uniform(double low, double high);
  bool Chance(double probability) { return Uniform(0.0, 1.0) < probability; }
  int Integer(int low, int high);  // Both inclusive.

  std::mt19937 rng;
  OcpLayout layout;
  std::shared_ptr<const OcpOffsets> offsets;
  StoredMatrix hessian;
  StoredMatrix jacobian;
  KktSystem system;
};

}  // namespace talweg::riccati
