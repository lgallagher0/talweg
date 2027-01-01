#include "slop/problem/manifold.h"

#include <cmath>
#include <utility>

#include "Eigen/Geometry"
#include "Eigen/QR"

namespace slop {
namespace {

class EuclideanManifold final : public Manifold {
 public:
  explicit EuclideanManifold(Index size) : size_(size) {}

  Index point_size() const override { return size_; }
  Index tangent_size() const override { return size_; }

  void Integrate(const ConstVectorRef& x, const ConstVectorRef& dx,
                 VectorRef result) const override {
    result = x + dx;
  }

  void Difference(const ConstVectorRef& from, const ConstVectorRef& to,
                  VectorRef dx) const override {
    dx = to - from;
  }

  void DifferenceJacobians(const ConstVectorRef&, const ConstVectorRef&,
                           MatrixRef d_from, MatrixRef d_to) const override {
    d_from.dense().setIdentity();
    d_from.dense() *= -1.0;
    d_to.dense().setIdentity();
  }

  std::optional<Index> FlatCoordinate(Index point_index) const override {
    return point_index;
  }

  void IntegrateJacobian(const ConstVectorRef&,
                         MatrixRef jacobian) const override {
    jacobian.dense().setIdentity();
  }
  void DifferenceJacobian(const ConstVectorRef&,
                          MatrixRef jacobian) const override {
    jacobian.dense().setIdentity();
  }
  void AddIntegrateHessian(const ConstVectorRef&, const ConstVectorRef&,
                           MatrixRef) const override {}

  bool is_euclidean() const override { return true; }

 private:
  Index size_;
};

class ConstantManifold final : public Manifold {
 public:
  explicit ConstantManifold(Index size) : size_(size) {}

  Index point_size() const override { return size_; }
  Index tangent_size() const override { return 0; }
  void Integrate(const ConstVectorRef& x, const ConstVectorRef&,
                 VectorRef result) const override {
    result = x;
  }
  void Difference(const ConstVectorRef&, const ConstVectorRef&,
                  VectorRef) const override {}
  void DifferenceJacobians(const ConstVectorRef&, const ConstVectorRef&,
                           MatrixRef, MatrixRef) const override {}
  void IntegrateJacobian(const ConstVectorRef&, MatrixRef) const override {}
  void DifferenceJacobian(const ConstVectorRef&, MatrixRef) const override {}
  void AddIntegrateHessian(const ConstVectorRef&, const ConstVectorRef&,
                           MatrixRef) const override {}
  bool is_euclidean() const override { return size_ == 0; }

 private:
  Index size_;
};

Eigen::Matrix3d Skew(const Eigen::Vector3d& v) {
  Eigen::Matrix3d m;
  m << 0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0;
  return m;
}

class QuaternionManifold final : public Manifold {
 public:
  Index point_size() const override { return 4; }
  Index tangent_size() const override { return 3; }

  void Integrate(const ConstVectorRef& x, const ConstVectorRef& dx,
                 VectorRef result) const override {
    const Eigen::Vector3d d = dx;
    const double angle = d.norm();
    // sin(angle / 2) / angle
    const double s = angle < 1e-4 ? 0.5 - angle * angle / 48.0
                                  : std::sin(0.5 * angle) / angle;
    const Eigen::Quaterniond step(std::cos(0.5 * angle), s * d[0], s * d[1],
                                  s * d[2]);
    const Eigen::Quaterniond q(Eigen::Vector4d{x});
    // Without this, rounding errors would add up over many steps.
    // Undefined at zero, which normalized() would let pass.
    const Eigen::Quaterniond moved = q * step;
    result = moved.coeffs() / moved.norm();
  }

  void Difference(const ConstVectorRef& from, const ConstVectorRef& to,
                  VectorRef dx) const override {
    dx = Log(from, to);
  }

  void DifferenceJacobians(const ConstVectorRef& from, const ConstVectorRef& to,
                           MatrixRef d_from, MatrixRef d_to) const override {
    const Eigen::Matrix3d inverse = InverseRight(Log(from, to));
    d_to.dense() = inverse;
    d_from.dense() = -inverse.transpose();
  }

  void DifferenceRateJacobians(const ConstVectorRef& from,
                               const ConstVectorRef& to,
                               const ConstVectorRef& velocity, MatrixRef d_from,
                               MatrixRef d_to) const override {
    const Eigen::Vector3d d = Log(from, to), v = velocity;
    const double angle = d.norm();
    const double c = Coefficient(angle);
    // c'(angle) / angle, using the series near zero.
    const double dc = angle < 1e-2
                          ? 1.0 / 360.0 + angle * angle / 7560.0
                          : (std::pow(0.5 * angle / std::sin(0.5 * angle), 2) -
                             1.0 - c * angle * angle) /
                                std::pow(angle, 4);
    const Eigen::Vector3d cross = d.cross(v);
    const Eigen::Matrix3d slope = -0.5 * Skew(v) -
                                  c * (Skew(cross) + Skew(d) * Skew(v)) +
                                  dc * d.cross(cross) * d.transpose();
    const Eigen::Matrix3d inverse = InverseRight(d);
    d_from.dense() = -slope * inverse.transpose();
    d_to.dense() = slope * inverse;
  }

  void IntegrateJacobian(const ConstVectorRef& x,
                         MatrixRef jacobian) const override {
    jacobian.dense() = 0.5 * Tangents(x);
  }

  void DifferenceJacobian(const ConstVectorRef& x,
                          MatrixRef jacobian) const override {
    jacobian.dense() = 2.0 * Tangents(x).transpose();
  }

  void AddIntegrateHessian(const ConstVectorRef& x,
                           const ConstVectorRef& weights,
                           MatrixRef hessian) const override {
    // exp(d) = (d / 2, 1 - |d|^2 / 8) to second order.
    hessian.dense().diagonal().array() -= 0.25 * weights.dot(x);
  }

 private:
  // The derivative of x * (v, w) with respect to v.
  static Eigen::Matrix<double, 4, 3> Tangents(const ConstVectorRef& x) {
    Eigen::Matrix<double, 4, 3> m;
    m << x[3], -x[2], x[1],  //
        x[2], x[3], -x[0],   //
        -x[1], x[0], x[3],   //
        -x[0], -x[1], -x[2];
    return m;
  }

  static double Coefficient(double angle) {
    const double half = 0.5 * angle;
    return angle < 1e-3 ? 1.0 / 12.0 + angle * angle / 720.0
                        : (1.0 - half * std::cos(half) / std::sin(half)) /
                              (angle * angle);
  }

  static Eigen::Matrix3d InverseRight(const Eigen::Vector3d& d) {
    const Eigen::Matrix3d skew = Skew(d);
    return Eigen::Matrix3d::Identity() + 0.5 * skew +
           Coefficient(d.norm()) * skew * skew;
  }

  static Eigen::Vector3d Log(const ConstVectorRef& from,
                             const ConstVectorRef& to) {
    const Eigen::Quaterniond a(Eigen::Vector4d{from});
    const Eigen::Quaterniond b(Eigen::Vector4d{to});
    const Eigen::Quaterniond q = a.conjugate() * b;
    // q and -q are the same rotation. Take the one of less than half a turn.
    const double w = std::abs(q.w());
    const Eigen::Vector3d v = q.w() < 0.0 ? Eigen::Vector3d(-q.vec()) : q.vec();
    const double norm = v.norm();
    if (norm < 1e-10 * w) return 2.0 / w * v;
    return 2.0 * std::atan2(norm, w) / norm * v;
  }
};

class ProductManifold final : public Manifold {
 public:
  explicit ProductManifold(std::vector<std::shared_ptr<const Manifold>> parts) {
    for (std::shared_ptr<const Manifold>& manifold : parts) {
      const Part part{.manifold = std::move(manifold),
                      .point = point_size_,
                      .step = tangent_size_};
      for (Index i = 0; i < part.manifold->point_size(); ++i) {
        std::optional<Index> flat = part.manifold->FlatCoordinate(i);
        if (flat.has_value()) *flat += part.step;
        flat_.push_back(flat);
      }
      point_size_ += part.manifold->point_size();
      tangent_size_ += part.manifold->tangent_size();
      euclidean_ = euclidean_ && part.manifold->is_euclidean();
      parts_.push_back(part);
    }
  }

  Index point_size() const override { return point_size_; }
  Index tangent_size() const override { return tangent_size_; }

  void Integrate(const ConstVectorRef& x, const ConstVectorRef& dx,
                 VectorRef result) const override {
    for (const Part& p : parts_) {
      p.manifold->Integrate(p.Point(x), p.Step(dx),
                            result.segment(p.point, p.manifold->point_size()));
    }
  }

  void Difference(const ConstVectorRef& from, const ConstVectorRef& to,
                  VectorRef dx) const override {
    for (const Part& p : parts_) {
      p.manifold->Difference(p.Point(from), p.Point(to),
                             dx.segment(p.step, p.manifold->tangent_size()));
    }
  }

  void DifferenceJacobians(const ConstVectorRef& from, const ConstVectorRef& to,
                           MatrixRef d_from, MatrixRef d_to) const override {
    d_from.dense().setZero();
    d_to.dense().setZero();
    for (const Part& p : parts_) {
      const Index n = p.manifold->tangent_size();
      p.manifold->DifferenceJacobians(p.Point(from), p.Point(to),
                                      d_from.Block(p.step, p.step, n, n),
                                      d_to.Block(p.step, p.step, n, n));
    }
  }

  void DifferenceRateJacobians(const ConstVectorRef& from,
                               const ConstVectorRef& to,
                               const ConstVectorRef& velocity, MatrixRef d_from,
                               MatrixRef d_to) const override {
    d_from.dense().setZero();
    d_to.dense().setZero();
    for (const Part& p : parts_) {
      const Index n = p.manifold->tangent_size();
      if (!p.manifold->is_euclidean() && n > 0)
        p.manifold->DifferenceRateJacobians(p.Point(from), p.Point(to),
                                            p.Step(velocity),
                                            d_from.Block(p.step, p.step, n, n),
                                            d_to.Block(p.step, p.step, n, n));
    }
  }

  std::optional<Index> FlatCoordinate(Index i) const override {
    return flat_[i];
  }

  void IntegrateJacobian(const ConstVectorRef& x,
                         MatrixRef jacobian) const override {
    jacobian.dense().setZero();
    for (const Part& p : parts_) {
      p.manifold->IntegrateJacobian(
          p.Point(x), jacobian.Block(p.point, p.step, p.manifold->point_size(),
                                     p.manifold->tangent_size()));
    }
  }

  void DifferenceJacobian(const ConstVectorRef& x,
                          MatrixRef jacobian) const override {
    jacobian.dense().setZero();
    for (const Part& p : parts_) {
      p.manifold->DifferenceJacobian(
          p.Point(x),
          jacobian.Block(p.step, p.point, p.manifold->tangent_size(),
                         p.manifold->point_size()));
    }
  }

  void AddIntegrateHessian(const ConstVectorRef& x,
                           const ConstVectorRef& weights,
                           MatrixRef hessian) const override {
    for (const Part& p : parts_) {
      const Index n = p.manifold->tangent_size();
      p.manifold->AddIntegrateHessian(p.Point(x), p.Point(weights),
                                      hessian.Block(p.step, p.step, n, n));
    }
  }

  bool is_euclidean() const override { return euclidean_; }

  void ForEachPart(VisitPart visit) const override {
    for (const Part& p : parts_) {
      p.manifold->ForEachPart(
          [&](const Manifold& part, Index point, Index step) {
            visit(part, p.point + point, p.step + step);
          });
    }
  }

 private:
  struct Part {
    std::shared_ptr<const Manifold> manifold;
    Index point = 0;
    Index step = 0;

    ConstVectorRef Point(const ConstVectorRef& x) const {
      return x.segment(point, manifold->point_size());
    }
    ConstVectorRef Step(const ConstVectorRef& dx) const {
      return dx.segment(step, manifold->tangent_size());
    }
  };

  std::vector<Part> parts_;
  std::vector<std::optional<Index>> flat_;
  Index point_size_ = 0;
  Index tangent_size_ = 0;
  bool euclidean_ = true;
};

}  // namespace

void Manifold::DifferenceRateJacobians(const ConstVectorRef& from,
                                       const ConstVectorRef& to,
                                       const ConstVectorRef& velocity,
                                       MatrixRef d_from, MatrixRef d_to) const {
  const Index n = tangent_size();
  Eigen::VectorXd step = Eigen::VectorXd::Zero(n), moved(point_size());
  Eigen::MatrixXd unused(n, n), plus(n, n), minus(n, n);
  constexpr double h = 1e-5;
  for (bool first : {true, false}) {
    for (Index i = 0; i < n; ++i) {
      const auto evaluate = [&](double delta, Eigen::MatrixXd& jacobian) {
        step[i] = delta;
        Integrate(first ? from : to, step, moved);
        if (first)
          DifferenceJacobians(moved, to, unused, jacobian);
        else
          DifferenceJacobians(from, moved, unused, jacobian);
      };
      evaluate(h, plus);
      evaluate(-h, minus);
      step[i] = 0;
      (first ? d_from : d_to).dense().col(i) =
          (plus - minus) * velocity / (2 * h);
    }
  }
}

void Manifold::IntegrateJacobian(const ConstVectorRef& x,
                                 MatrixRef jacobian) const {
  const double h = 6e-6;
  Eigen::VectorXd dx = Eigen::VectorXd::Zero(tangent_size());
  Eigen::VectorXd plus(point_size()), minus(point_size());
  for (Index j = 0; j < tangent_size(); ++j) {
    dx[j] = h;
    Integrate(x, dx, plus);
    dx[j] = -h;
    Integrate(x, dx, minus);
    dx[j] = 0.0;
    jacobian.dense().col(j) = (plus - minus) / (2.0 * h);
  }
}

void Manifold::DifferenceJacobian(const ConstVectorRef& x,
                                  MatrixRef jacobian) const {
  // Moving y off the manifold has no effect, so this is the pseudoinverse.
  Eigen::MatrixXd integrate(point_size(), tangent_size());
  IntegrateJacobian(x, integrate);
  jacobian.dense() =
      integrate.completeOrthogonalDecomposition().pseudoInverse();
}

void Manifold::AddIntegrateHessian(const ConstVectorRef& x,
                                   const ConstVectorRef& weights,
                                   MatrixRef hessian) const {
  const double h = 1e-4;
  Eigen::VectorXd dx = Eigen::VectorXd::Zero(tangent_size());
  Eigen::VectorXd point(point_size());
  const auto value = [&](Index i, double a, Index j, double b) {
    dx[i] += a * h;
    dx[j] += b * h;
    Integrate(x, dx, point);
    dx.setZero();
    return weights.dot(point - x);
  };
  for (Index j = 0; j < tangent_size(); ++j) {
    for (Index i = j; i < tangent_size(); ++i) {
      hessian(i, j) += (value(i, 1, j, 1) - value(i, 1, j, -1) -
                        value(i, -1, j, 1) + value(i, -1, j, -1)) /
                       (4.0 * h * h);
    }
  }
}

std::shared_ptr<const Manifold> Euclidean(Index size) {
  return std::make_shared<EuclideanManifold>(size);
}

std::shared_ptr<const Manifold> Constant(Index size) {
  return std::make_shared<ConstantManifold>(size);
}

std::shared_ptr<const Manifold> UnitQuaternion() {
  return std::make_shared<QuaternionManifold>();
}

std::shared_ptr<const Manifold> Product(
    std::vector<std::shared_ptr<const Manifold>> parts) {
  return std::make_shared<ProductManifold>(std::move(parts));
}

}  // namespace slop
