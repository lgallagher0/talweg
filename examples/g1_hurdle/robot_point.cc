#include "robot_point.h"

#include <utility>

#include "pinocchio/algorithm/constrained-dynamics-derivatives.hpp"
#include "pinocchio/algorithm/impulse-dynamics-derivatives.hpp"
#include "pinocchio/algorithm/impulse-dynamics.hpp"
#include "pinocchio/algorithm/jacobian.hpp"
#include "pinocchio/algorithm/kinematics.hpp"

namespace g1 {

namespace pin = pinocchio;

RobotPoint::RobotPoint(std::shared_ptr<const Robot> robot, Feet feet, Kind kind)
    : robot_(std::move(robot)),
      feet_(std::move(feet)),
      kind_(kind),
      torque_(Eigen::VectorXd::Zero(kNv)),
      result_(Eigen::VectorXd::Zero(kNv)),
      data_(robot_->model) {
  for (Side side : feet_) {
    contacts_.emplace_back(pin::CONTACT_6D, robot_->model, robot_->ankle[side],
                           robot_->sole, pin::LOCAL);
    contact_data_.emplace_back(contacts_.back());
  }
  pin::initConstraintDynamics(robot_->model, data_, contacts_, contact_data_);
  const Index rows = 6 * static_cast<Index>(feet_.size());
  forces_.setZero(rows);
  derivatives_.result.setZero(kNv, 2 * kNv + kJoints);
  derivatives_.forces.setZero(rows, 2 * kNv + kJoints);
}

void RobotPoint::Compute(const slop::StagePoint& at) {
  differentiated_ = false;
  q_ = at.x.head(kNq);
  v_ = at.x.segment(kNq, kNv);
  const pin::Model& model = robot_->model;
  pin::ProximalSettings settings;
  if (kind_ == kImpact) {
    result_ = pin::impulseDynamics(model, data_, q_, v_, contacts_,
                                   contact_data_, 0.0, settings);
  } else {
    torque_.tail(at.u.size()) = at.u;  // The last stage has none.
    result_ = pin::constraintDynamics(model, data_, q_, v_, torque_, contacts_,
                                      contact_data_, settings);
  }
  for (size_t i = 0; i < feet_.size(); ++i) {
    forces_.segment<6>(6 * i) = contact_data_[i].contact_force.toVector();
  }
}

const RobotPoint::Derivatives& RobotPoint::derivatives() const {
  if (!differentiated_) Differentiate();
  return derivatives_;
}

void RobotPoint::Differentiate() const {
  differentiated_ = true;
  const pin::Model& model = robot_->model;
  auto& [result, forces] = derivatives_;
  if (kind_ == kImpact) {
    data_.dvc_dq.setZero();  // Pinocchio adds to what the last call left.
    pin::computeImpulseDynamicsDerivatives(
        model, data_, contacts_, contact_data_, 0.0, pin::ProximalSettings());
  } else {
    pin::computeConstraintDynamicsDerivatives(model, data_, contacts_,
                                              contact_data_);
    result.rightCols(kJoints) = data_.ddq_dtau.rightCols(kJoints);
    forces.rightCols(kJoints) = data_.dlambda_dtau.rightCols(kJoints);
  }
  result.leftCols(kNv) = data_.ddq_dq;
  result.middleCols(kNv, kNv) = data_.ddq_dv;
  // For an impact Pinocchio gives the derivatives of the change of velocity.
  if (kind_ == kImpact) result.middleCols(kNv, kNv).diagonal().array() += 1.0;
  forces.leftCols(kNv) = data_.dlambda_dq;
  forces.middleCols(kNv, kNv) = data_.dlambda_dv;
}

void RobotPoint::AddGradient(pin::JointIndex joint,
                             const Eigen::Vector3d& position,
                             const Eigen::Vector3d& direction, Row row) const {
  if (!differentiated_) Differentiate();
  // Column i of J is the motion of the joint, at the world's origin, that a
  // step of velocity i causes.
  Eigen::Matrix<double, 6, 1> pull;
  pull << direction, position.cross(direction);
  const pin::Model& model = robot_->model;
  for (; joint > 0; joint = model.parents[joint]) {
    const Index first = model.idx_vs[joint], size = model.nvs[joint];
    row.segment(first, size).noalias() +=
        pull.transpose() * data_.J.middleCols(first, size);
  }
}

}  // namespace g1
