// Optimal control: a cart on a rail swings up a pole of one link, then one of
// two. The joints have no motor. Under a steady full force the links would hang
// at most 32 degrees from the vertical, so they have to gain speed in swings.

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <type_traits>
#include <utility>

#include "slop/slop.h"

constexpr double kCart = 1.0;    // kg
constexpr double kMass = 0.3;    // kg, at the end of each link.
constexpr double kLength = 0.5;  // m, of each link.
constexpr double kForce = 8.0;   // N
constexpr double kRail = 1.0;    // m, to each side.

// The positions are q = (cart, angle of each link from hanging). The velocities
// v follow them in the state. The control is the force on the cart.
template <int kLinks>
bool SwingUp() {
  constexpr int kSize = 1 + kLinks;
  auto acceleration = [](auto&& q, auto&& v, auto&& u, auto&& a) {
    using std::cos, std::sin;
    using T = std::decay_t<decltype(a[0])>;
    // The equations of motion are mass * a = force.
    Eigen::Matrix<T, kSize, kSize> mass;
    Eigen::Matrix<T, kSize, 1> force;
    mass(0, 0) = T(kCart + kLinks * kMass);
    force[0] = u[0];
    for (int i = 1; i < kSize; ++i) {
      // Link i carries its own mass and those further out.
      const double moment = (kSize - i) * kMass * kLength;
      mass(0, i) = mass(i, 0) = moment * cos(q[i]);
      force[0] += moment * sin(q[i]) * v[i] * v[i];
      force[i] = -moment * 9.81 * sin(q[i]);
      for (int j = 1; j < kSize; ++j) {
        const double inertia =
            (kSize - std::max(i, j)) * kMass * kLength * kLength;
        mass(i, j) = inertia * cos(q[i] - q[j]);
        force[i] -= inertia * sin(q[i] - q[j]) * v[j] * v[j];
      }
    }
    const Eigen::Matrix<T, kSize, 1> solved = mass.inverse() * force;
    for (int i = 0; i < kSize; ++i) a[i] = solved[i];
  };
  auto effort = [](auto&& /*x*/, auto&& u, auto&& out) { out[0] = u[0]; };

  slop::Phase swing(slop::Euclidean(2 * kSize), /*num_controls=*/1);
  swing.SetAcceleration(slop::Autodiff(kSize, acceleration));
  swing.AddResidual("effort", slop::Autodiff(1, effort));
  swing.SetControlBounds({.lower = -kForce, .upper = kForce});
  // Only the position of the cart is limited.
  Eigen::VectorXd limit = Eigen::VectorXd::Constant(2 * kSize, slop::kInfinity);
  limit[0] = kRail;
  swing.SetStateBounds({.lower = -limit, .upper = limit});

  // At the end the links are upright, and all is at rest where it started.
  Eigen::VectorXd upright = Eigen::VectorXd::Zero(2 * kSize);
  upright.segment(1, kLinks).setConstant(std::numbers::pi);
  slop::StageBuilder goal(slop::Euclidean(2 * kSize), /*num_controls=*/0);
  goal.SetStateBounds(slop::Equal(upright));

  constexpr int kIntervals = 80;
  slop::OcpProblem problem(
      /*initial_state=*/Eigen::VectorXd::Zero(2 * kSize));
  swing.AddStages({.intervals = kIntervals, .duration = 4.0, .steps = 2},
                  &problem);
  problem.AddStage(goal.Build());

  auto solver =
      slop::Solver::Create(std::move(problem), slop::presets::InteriorPoint());
  if (!solver.ok()) {
    std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
    return false;
  }
  // The guess turns the links at an even pace, without force.
  slop::Trajectory guess = solver->MakeTrajectory();
  for (int k = 1; k <= kIntervals; ++k) {
    guess.state(k) = upright * k / kIntervals;
  }
  const slop::SolveResult result = solver->Solve(guess);
  std::printf("%d link(s): %s, %d iterations, objective %.4f\n", kLinks,
              slop::ToString(result.status),
              static_cast<int>(result.stats.iterations), result.objective);
  return result.status == slop::SolveStatus::kConverged;
}

int main() {
  const bool one = SwingUp<1>();
  const bool two = SwingUp<2>();
  return one && two ? 0 : 1;
}
