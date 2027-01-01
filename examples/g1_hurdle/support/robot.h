// The Unitree G1: its model in Pinocchio, its soles, limits and capsules.

#pragma once

#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pinocchio/multibody.hpp"
#include "slop/slop.h"

namespace g1 {

using slop::Index;

// The state is x = [q, v, t]: 30 coordinates of the configuration (position and
// quaternion of the pelvis, then 23 joint angles), 29 velocities and the time.
// Terms of a Phase do not learn the time, so it is a state with t' = 1.
constexpr int kNq = 30, kNv = 29, kJoints = 23;
constexpr int kPoint = kNq + kNv + 1;  // Size of a state.
constexpr int kTangent = 2 * kNv + 1;  // Size of a step.

std::shared_ptr<const slop::Manifold> States();

enum Side { kLeft, kRight };
using Feet = std::vector<Side>;  // Those on the ground.

// A point that moves with a joint.
struct BodyPoint {
  pinocchio::JointIndex joint;
  Eigen::Vector3d at;
};

struct Capsule {
  BodyPoint start, end;
  double radius;
};

struct Robot {
  Robot();

  pinocchio::Model model;
  double weight;  // In newtons.
  Eigen::VectorXd torque_limit;
  slop::Bounds state_bounds;  // Of the joints' angles and speeds.

  // Half the size of each sole, and `count` of its corners, at most 4.
  static constexpr double kHalfLength = 0.08, kHalfWidth = 0.025;
  std::array<pinocchio::JointIndex, 2> ankle;  // The joints that move them.
  pinocchio::SE3 sole;                         // The same at both ankles.
  std::vector<BodyPoint> Corners(const Feet& feet, int count) const;

  // That could touch: two parts of the robot, or a leg and the hurdle.
  std::vector<std::pair<Capsule, Capsule>> pairs;
};

struct Segment {
  Eigen::Vector3d start, end;
  Eigen::Vector3d At(double s) const { return start + s * (end - start); }
};

// Where two segments are closest, from 0 at the start to 1 at the end of each.
// See C. Ericson, Real-Time Collision Detection, 5.1.9.
std::pair<double, double> Closest(const Segment& a, const Segment& b);

}  // namespace g1
