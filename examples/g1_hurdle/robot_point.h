// Everything the problem asks of Pinocchio at one point of the motion.

#pragma once

#include <memory>
#include <vector>

#include "pinocchio/algorithm/constrained-dynamics.hpp"
#include "slop/slop.h"
#include "support/robot.h"

namespace g1 {

// A value for Phase::Share: the library calls Compute() once at each point, and
// then every term there reads the results.
//
// The derivatives wait until a term asks for them, since a line search needs
// values only. They are cached in `mutable` members. That is safe because each
// stage has copies of its own and uses them from one thread.
class RobotPoint {
 public:
  enum Kind {
    kMotion,  // Accelerations and contact forces, for the given torques.
    kImpact,  // Velocities after the feet land, and the impulses on them.
  };
  RobotPoint(std::shared_ptr<const Robot> robot, Feet feet, Kind kind);
  // Starts afresh, since a copy of Pinocchio's data does not work.
  RobotPoint(const RobotPoint& other)
      : RobotPoint(other.robot_, other.feet_, other.kind_) {}

  void Compute(const slop::StagePoint& at);

  const Robot& robot() const { return *robot_; }

  // Accelerations, or velocities after an impact. With `Derivatives`, rows of
  // kNv by steps of q, v and the joint torques.
  const Eigen::VectorXd& result() const { return result_; }
  // Force and moment of the ground on each planted sole, in the sole's axes, or
  // their impulses.
  Eigen::Ref<const Eigen::VectorXd> forces() const { return forces_; }
  struct Derivatives {
    Eigen::MatrixXd result, forces;  // Columns [q, v, torques].
  };
  const Derivatives& derivatives() const;

  Eigen::Vector3d Position(const BodyPoint& p) const {
    return data_.oMi[p.joint].act(p.at);
  }
  using Row = Eigen::Ref<Eigen::RowVectorXd, 0, Eigen::InnerStride<>>;
  // Adds the derivative of direction' * (position of a point that is at
  // `position` and moves with `joint`) to a row, whose first entries are steps
  // of q.
  void AddGradient(pinocchio::JointIndex joint, const Eigen::Vector3d& position,
                   const Eigen::Vector3d& direction, Row row) const;

 private:
  void Differentiate() const;

  std::shared_ptr<const Robot> robot_;
  Feet feet_;
  Kind kind_;
  std::vector<pinocchio::RigidConstraintModel> contacts_;
  Eigen::VectorXd q_, v_, torque_, result_, forces_;
  // Pinocchio's workspace, which the derivatives start from and add to.
  mutable pinocchio::Data data_;
  mutable std::vector<pinocchio::RigidConstraintData> contact_data_;
  mutable Derivatives derivatives_;
  mutable bool differentiated_ = false;
};

}  // namespace g1
