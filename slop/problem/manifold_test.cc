#include "slop/problem/manifold.h"

#include <memory>
#include <vector>

#include "Eigen/Geometry"
#include "gtest/gtest.h"

namespace slop {
namespace {

// Forwards only what a user has to write, so the base class fills in the rest.
class Minimal final : public Manifold {
 public:
  explicit Minimal(std::shared_ptr<const Manifold> m) : m_(std::move(m)) {}
  Index point_size() const override { return m_->point_size(); }
  Index tangent_size() const override { return m_->tangent_size(); }
  void Integrate(const ConstVectorRef& x, const ConstVectorRef& dx,
                 VectorRef result) const override {
    m_->Integrate(x, dx, result);
  }
  void Difference(const ConstVectorRef& from, const ConstVectorRef& to,
                  VectorRef dx) const override {
    m_->Difference(from, to, dx);
  }
  void DifferenceJacobians(const ConstVectorRef& from, const ConstVectorRef& to,
                           MatrixRef a, MatrixRef b) const override {
    m_->DifferenceJacobians(from, to, a, b);
  }

 private:
  std::shared_ptr<const Manifold> m_;
};

std::shared_ptr<const Manifold> Robot() {
  return Product({Euclidean(2), UnitQuaternion(), Euclidean(1)});
}

Eigen::VectorXd RobotPoint(double angle) {
  Eigen::VectorXd x(7);
  const Eigen::Vector3d axis = Eigen::Vector3d(1.0, -2.0, 0.5).normalized();
  x << 1.0, 2.0, Eigen::Quaterniond(Eigen::AngleAxisd(angle, axis)).coeffs(),
      3.0;
  return x;
}

TEST(ManifoldTest, QuaternionStepsAreInTheBodyFrame) {
  const Eigen::Quaterniond q(Eigen::AngleAxisd(0.7, Eigen::Vector3d::UnitX()));
  const Eigen::Vector3d d(0.1, -0.4, 0.3);
  Eigen::VectorXd result(4);
  UnitQuaternion()->Integrate(q.coeffs(), d, result);
  const Eigen::Matrix3d expected =
      q.toRotationMatrix() *
      Eigen::AngleAxisd(d.norm(), d.normalized()).toRotationMatrix();
  EXPECT_LT((Eigen::Quaterniond(Eigen::Vector4d(result)).toRotationMatrix() -
             expected)
                .norm(),
            1e-14);
}

TEST(ManifoldTest, DifferenceInvertsIntegrate) {
  const auto robot = Robot();
  const Eigen::VectorXd x = RobotPoint(0.8);
  for (double size : {0.0, 1e-12, 1e-6, 1e-3, 1.0, 1.7}) {
    Eigen::VectorXd d(6), y(7), back(6);
    d << 1.0, 2.0, 1.0, -1.0, 1.0, 5.0;
    d *= size;
    robot->Integrate(x, d, y);
    EXPECT_NEAR(y.segment(2, 4).norm(), 1.0, 1e-15);
    robot->Difference(x, y, back);
    EXPECT_LT((back - d).norm(), 1e-14 * (1.0 + size) + 1e-10 * size);
    // -q is the same rotation.
    y.segment(2, 4) *= -1.0;
    robot->Difference(x, y, back);
    EXPECT_LT((back - d).norm(), 1e-14 * (1.0 + size) + 1e-10 * size);
    // `result` may be `x`.
    Eigen::VectorXd in_place = x;
    robot->Integrate(in_place, d, in_place);
    robot->Integrate(x, d, y);
    EXPECT_EQ(in_place, y);
  }
}

TEST(ManifoldTest, DifferenceJacobians) {
  const auto robot = Robot();
  for (double angle : {0.0, 1e-5, 9e-4, 1.1e-3, 0.5, 2.0, 3.0}) {
    const Eigen::VectorXd from = RobotPoint(0.3);
    Eigen::VectorXd to(7), d(6);
    d << 0.5, 0.1, Eigen::Vector3d(2.0, 1.0, -1.0).normalized() * angle, 1.0;
    robot->Integrate(from, d, to);
    Eigen::MatrixXd d_from(6, 6), d_to(6, 6);
    robot->DifferenceJacobians(from, to, d_from, d_to);
    const Eigen::VectorXd velocity = Eigen::VectorXd::LinSpaced(6, -1, 2);
    Eigen::MatrixXd a(6, 6), b(6, 6), numeric_a(6, 6), numeric_b(6, 6);
    robot->DifferenceRateJacobians(from, to, velocity, a, b);
    Minimal(robot).DifferenceRateJacobians(from, to, velocity, numeric_a,
                                           numeric_b);
    EXPECT_LT((a - numeric_a).norm(), 1e-8);
    EXPECT_LT((b - numeric_b).norm(), 1e-8);

    const double h = 1e-6;
    for (Index j = 0; j < 6; ++j) {
      const Eigen::VectorXd e = h * Eigen::VectorXd::Unit(6, j);
      Eigen::VectorXd moved(7), plus(6), minus(6);
      robot->Integrate(to, e, moved);
      robot->Difference(from, moved, plus);
      robot->Integrate(to, -e, moved);
      robot->Difference(from, moved, minus);
      EXPECT_LT((d_to.col(j) - (plus - minus) / (2 * h)).norm(), 1e-8);
      robot->Integrate(from, e, moved);
      robot->Difference(moved, to, plus);
      robot->Integrate(from, -e, moved);
      robot->Difference(moved, to, minus);
      EXPECT_LT((d_from.col(j) - (plus - minus) / (2 * h)).norm(), 1e-8);
    }
  }
}

TEST(ManifoldTest, CoordinateDerivativesMatchTheDefaults) {
  const auto robot = Robot();
  const Minimal minimal(robot);
  const Eigen::VectorXd x = RobotPoint(0.8);
  const Eigen::VectorXd w = Eigen::VectorXd::LinSpaced(7, -1.0, 2.0);
  Eigen::MatrixXd a(7, 6), b(7, 6), c(6, 7), d(6, 7);
  robot->IntegrateJacobian(x, a);
  minimal.IntegrateJacobian(x, b);
  EXPECT_LT((a - b).norm(), 1e-9);
  robot->DifferenceJacobian(x, c);
  minimal.DifferenceJacobian(x, d);
  EXPECT_LT((c - d).norm(), 1e-8);
  EXPECT_LT((c * a - Eigen::MatrixXd::Identity(6, 6)).norm(), 1e-14);
  Eigen::MatrixXd e = Eigen::MatrixXd::Zero(6, 6), f = e;
  robot->AddIntegrateHessian(x, w, e);
  minimal.AddIntegrateHessian(x, w, f);
  EXPECT_GT(e.norm(), 0.1);
  EXPECT_LT((e - f).norm(), 1e-6);
}

TEST(ManifoldTest, FlatCoordinates) {
  const auto robot = Robot();
  EXPECT_EQ(robot->FlatCoordinate(1), 1);
  EXPECT_EQ(robot->FlatCoordinate(3), std::nullopt);
  EXPECT_EQ(robot->FlatCoordinate(6), 5);
  EXPECT_FALSE(robot->is_euclidean());
  EXPECT_TRUE(Product({Euclidean(1), Euclidean(2)})->is_euclidean());
}

}  // namespace
}  // namespace slop
