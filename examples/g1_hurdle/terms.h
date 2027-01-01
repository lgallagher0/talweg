// The functions that make up the problem. Most of them read a RobotPoint, which
// their phase shares.

#pragma once

#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "robot_point.h"
#include "support/reference.h"

namespace g1 {

using Eigen::Vector3d;
using slop::MatrixRef, slop::SharedValues, slop::StagePoint, slop::VectorRef;

class RobotTerm : public slop::StageTerm {
 public:
  RobotTerm(slop::Shared<RobotPoint> robot, Index size)
      : robot_(robot), size_(size) {}
  Index size() const override { return size_; }

 protected:
  // Already computed for the point at which the term is evaluated.
  const RobotPoint& At(const SharedValues& shared) const {
    return robot_(shared);
  }

 private:
  slop::Shared<RobotPoint> robot_;
  Index size_;
};

// x' = f(x, u): velocities, accelerations, and 1 for the time.
class Rate final : public RobotTerm {
 public:
  explicit Rate(slop::Shared<RobotPoint> robot) : RobotTerm(robot, kTangent) {}
  void Evaluate(const StagePoint& at, const SharedValues& shared,
                VectorRef rate, MatrixRef* jacobian) const override {
    const RobotPoint& robot = At(shared);
    rate << at.x.segment(kNq, kNv), robot.result(), 1.0;
    if (jacobian == nullptr) return;
    auto out = jacobian->dense();
    const Eigen::MatrixXd& slope = robot.derivatives().result;
    out.block(0, kNv, kNv, kNv).setIdentity();
    out.block(kNv, 0, kNv, 2 * kNv) = slope.leftCols(2 * kNv);
    out.block(kNv, kTangent, kNv, kJoints) = slope.rightCols(kJoints);
  }
};

// The state after feet land: the same pose and time, with other velocities.
class Impact final : public RobotTerm {
 public:
  explicit Impact(slop::Shared<RobotPoint> robot) : RobotTerm(robot, kPoint) {}
  void Evaluate(const StagePoint& at, const SharedValues& shared,
                VectorRef next, MatrixRef* jacobian) const override {
    const RobotPoint& robot = At(shared);
    next = at.x;
    next.segment(kNq, kNv) = robot.result();
    if (jacobian == nullptr) return;
    auto out = jacobian->dense();
    out.setIdentity();
    out.block(kNv, 0, kNv, 2 * kNv) =
        robot.derivatives().result.leftCols(2 * kNv);
  }
};

// Positive while no planted sole slips, tips over, twists or is pulled at. In
// units of `unit`, a force or an impulse.
class Grip final : public RobotTerm {
 public:
  Grip(slop::Shared<RobotPoint> robot, const Feet& feet, double unit)
      : RobotTerm(robot, kRows * feet.size()), limits_(kRows, 6) {
    // A pyramid inside the friction cone.
    const double slide = kFriction / std::sqrt(2.0);
    const double l = Robot::kHalfLength, w = Robot::kHalfWidth;
    const double twist = kFriction * w;
    limits_ << 1, 0, slide, 0, 0, 0, -1, 0, slide, 0, 0, 0,   // Slides.
        0, 1, slide, 0, 0, 0, 0, -1, slide, 0, 0, 0,          //
        0, 0, 1, 1 / w, 0, 0, 0, 0, 1, -1 / w, 0, 0,          // Tips sideways.
        0, 0, 1, 0, 1 / l, 0, 0, 0, 1, 0, -1 / l, 0,          // Or forwards.
        0, 0, 1, 0, 0, 1 / twist, 0, 0, 1, 0, 0, -1 / twist;  // Twists.
    limits_ /= unit;
  }
  void Evaluate(const StagePoint&, const SharedValues& shared, VectorRef out,
                MatrixRef* jacobian) const override {
    const RobotPoint& robot = At(shared);
    for (Index foot = 0; kRows * foot < size(); ++foot) {
      out.segment<kRows>(kRows * foot) =
          limits_ * robot.forces().segment<6>(6 * foot);
      if (jacobian == nullptr) continue;
      auto rows = jacobian->dense().middleRows(kRows * foot, kRows);
      const auto slope = robot.derivatives().forces.middleRows<6>(6 * foot);
      rows.leftCols(2 * kNv) = limits_ * slope.leftCols(2 * kNv);
      if (rows.cols() > kTangent) {  // An impact has no torques.
        rows.rightCols(kJoints) = limits_ * slope.rightCols(kJoints);
      }
    }
  }

 private:
  static constexpr double kFriction = 0.6;
  static constexpr int kRows = 10;
  Eigen::MatrixXd limits_;
};

// Of points above the ground.
class Heights final : public RobotTerm {
 public:
  Heights(slop::Shared<RobotPoint> robot, std::vector<BodyPoint> points)
      : RobotTerm(robot, points.size()), points_(std::move(points)) {}
  void Evaluate(const StagePoint&, const SharedValues& shared, VectorRef out,
                MatrixRef* jacobian) const override {
    const RobotPoint& robot = At(shared);
    if (jacobian != nullptr) jacobian->dense().setZero();
    for (Index i = 0; i < size(); ++i) {
      const Vector3d position = robot.Position(points_[i]);
      out[i] = position[2];
      if (jacobian == nullptr) continue;
      robot.AddGradient(points_[i].joint, position, Vector3d::UnitZ(),
                        jacobian->dense().row(i));
    }
  }

 private:
  std::vector<BodyPoint> points_;
};

// Between capsules that could touch. For a distance d and a sum r of two radii
// it is (d^2 - r^2) / (2 r): 0 and with slope 1 where they touch, and smooth
// where two axes cross.
class Clearance final : public RobotTerm {
 public:
  Clearance(slop::Shared<RobotPoint> robot, const Robot& model)
      : RobotTerm(robot, model.pairs.size()) {}
  void Evaluate(const StagePoint&, const SharedValues& shared, VectorRef out,
                MatrixRef* jacobian) const override {
    const RobotPoint& robot = At(shared);
    if (jacobian != nullptr) jacobian->dense().setZero();
    for (Index i = 0; i < size(); ++i) {
      const auto& [a, b] = robot.robot().pairs[i];
      const Segment first = {robot.Position(a.start), robot.Position(a.end)};
      const Segment second = {robot.Position(b.start), robot.Position(b.end)};
      const auto [s, t] = Closest(first, second);
      const Vector3d apart = first.At(s) - second.At(t);
      const double r = a.radius + b.radius + kMargin;
      out[i] = (apart.squaredNorm() - r * r) / (2 * r);
      if (jacobian == nullptr) continue;
      auto row = jacobian->dense().row(i);
      robot.AddGradient(a.start.joint, first.At(s), apart / r, row);
      robot.AddGradient(b.start.joint, second.At(t), -apart / r, row);
    }
  }

 private:
  static constexpr double kMargin = 0.01;  // For the motion between two checks.
};

// How far the state is from the reference at that time. Needs no RobotPoint.
class Tracking final : public slop::StageTerm {
 public:
  explicit Tracking(std::shared_ptr<const Reference> reference)
      : reference_(std::move(reference)), scale_(kTangent) {
    // A miss of 0.1 m costs as much as 0.1 rad, 1 m/s or 5 rad/s.
    const auto all = [](Index size, double miss) {
      return Eigen::VectorXd::Constant(size, 1.0 / miss);
    };
    scale_ << all(3, 0.1), all(3 + kJoints, 0.1),  // The pose,
        all(3, 1.0), all(3 + kJoints, 5.0),        // the velocities
        0.0;                                       // and the time.
  }
  Index size() const override { return kTangent; }
  void Evaluate(const StagePoint& at, const SharedValues&, VectorRef miss,
                MatrixRef* jacobian) const override {
    Eigen::VectorXd rate;
    const Eigen::VectorXd target = reference_->At(at.x[kPoint - 1], &rate);
    States()->Difference(target, at.x, miss);
    miss.array() *= scale_.array();
    if (jacobian == nullptr) return;
    Eigen::MatrixXd by_target(kTangent, kTangent), by_state = by_target;
    States()->DifferenceJacobians(target, at.x, by_target, by_state);
    by_state.col(kTangent - 1) += by_target * rate;  // The target moves too.
    jacobian->dense().leftCols(kTangent) = scale_.asDiagonal() * by_state;
  }

 private:
  std::shared_ptr<const Reference> reference_;
  Eigen::VectorXd scale_;
};

}  // namespace g1
