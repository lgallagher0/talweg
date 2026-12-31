// Control problems for tests that are as irregular as the interface allows.

#pragma once

#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "Eigen/LU"
#include "talweg/core/random_test_util.h"
#include "talweg/problem/manifold.h"
#include "talweg/problem/ocp_problem.h"
#include "talweg/problem/stage.h"

namespace talweg {

// Random quadratic functions of w = [x, u, p], where x holds point coordinates.
struct QuadraticFunctions {
  QuadraticFunctions() = default;
  QuadraticFunctions(Index size, Index n, std::mt19937& random) {
    UniformReal uniform(-1.0, 1.0);
    const auto next = [&] { return uniform(random); };
    constant = Eigen::VectorXd::NullaryExpr(size, next);
    linear = Eigen::MatrixXd::NullaryExpr(size, n, next);
    for (Index i = 0; i < size; ++i) {
      const Eigen::MatrixXd a = Eigen::MatrixXd::NullaryExpr(n, n, next);
      quadratic.push_back(0.3 * (a + a.transpose()));
    }
  }

  Eigen::VectorXd Values(const Eigen::VectorXd& w) const {
    Eigen::VectorXd values = constant + linear * w;
    for (Index i = 0; i < values.size(); ++i) {
      values[i] += 0.5 * w.dot(quadratic[i] * w);
    }
    return values;
  }
  Eigen::MatrixXd Jacobian(const Eigen::VectorXd& w) const {
    Eigen::MatrixXd jacobian = linear;
    for (Index i = 0; i < linear.rows(); ++i) {
      jacobian.row(i) += w.transpose() * quadratic[i];
    }
    return jacobian;
  }

  Eigen::VectorXd constant;
  Eigen::MatrixXd linear;
  std::vector<Eigen::MatrixXd> quadratic;
};

// Every function is a random quadratic, with exact derivatives. The next state
// is a fixed point on its manifold moved by a quadratic step. Its Hessian is
// exact for a Euclidean next state only.
class RandomStage final : public Stage {
 public:
  struct Sizes {
    std::shared_ptr<const Manifold> state;
    std::shared_ptr<const Manifold> next_state;  // Null on the last stage.
    Index controls = 0;
    Index parameters = 0;
    std::vector<Index> constraints;  // Sizes of the groups.
    std::vector<ResidualGroup> residuals;
  };

  RandomStage(const Sizes& sizes, int seed) {
    structure_.state = sizes.state;
    structure_.next_state = sizes.next_state;
    structure_.num_controls = sizes.controls;
    structure_.num_parameters = sizes.parameters;
    structure_.residuals = sizes.residuals;
    structure_.cost_hessian = DerivativeSource::kAnalytic;
    structure_.dynamics_hessian = DerivativeSource::kAnalytic;
    structure_.constraint_hessian = DerivativeSource::kAnalytic;
    structure_.residual_hessian = DerivativeSource::kAnalytic;
    std::mt19937 random = SeededRandom(seed);
    Index num_constraints = 0;
    for (size_t g = 0; g < sizes.constraints.size(); ++g) {
      const Index size = sizes.constraints[g];
      num_constraints += size;
      // The first group holds equalities.
      structure_.constraints.push_back(
          {.name = "group " + std::to_string(g),
           .lower = Eigen::VectorXd::Constant(size, g == 0 ? 0.5 : -1.0),
           .upper = Eigen::VectorXd::Constant(size, g == 0 ? 0.5 : kInfinity),
           .soft = {}});
    }
    Index num_residuals = 0;
    for (const ResidualGroup& group : sizes.residuals) {
      num_residuals += group.size;
    }
    const Index n =
        sizes.state->point_size() + sizes.controls + sizes.parameters;
    cost_ = QuadraticFunctions(1, n, random);
    residuals_ = QuadraticFunctions(num_residuals, n, random);
    constraints_ = QuadraticFunctions(num_constraints, n, random);
    if (sizes.next_state != nullptr) {
      dynamics_ =
          QuadraticFunctions(sizes.next_state->tangent_size(), n, random);
      // Any valid point, away from the identity.
      origin_ = Eigen::VectorXd::Zero(sizes.next_state->point_size());
      for (Index i = 0; i < origin_.size(); ++i) {
        if (!sizes.next_state->FlatCoordinate(i).has_value()) origin_[i] = 0.5;
      }
    }
  }

  const StageStructure& structure() const override { return structure_; }
  StageStructure& mutable_structure() { return structure_; }

  void NewPoint(const StagePoint& at) override {
    ++new_points;
    w_.resize(at.x.size() + at.u.size() + at.parameters.size());
    w_ << at.x, at.u, at.parameters;
  }

  double Cost(const StagePoint& at, VectorRef* gradient) override {
    CheckCache(at);
    if (gradient != nullptr) {
      *gradient = (cost_.Jacobian(w_) * Points(at)).transpose();
    }
    return cost_.Values(w_)[0];
  }

  void Residuals(const StagePoint& at, VectorRef values,
                 MatrixRef* jacobian) override {
    CheckCache(at);
    values = residuals_.Values(w_);
    if (jacobian != nullptr) {
      jacobian->dense() = residuals_.Jacobian(w_) * Points(at);
    }
  }

  void Constraints(const StagePoint& at, VectorRef values,
                   MatrixRef* jacobian) override {
    CheckCache(at);
    values = constraints_.Values(w_);
    if (jacobian != nullptr) {
      jacobian->dense() = constraints_.Jacobian(w_) * Points(at);
    }
  }

  void Dynamics(const StagePoint& at, VectorRef next_state,
                MatrixRef* jacobian) override {
    CheckCache(at);
    ++dynamics_calls;
    const Eigen::VectorXd step = 0.3 * dynamics_.Values(w_);
    const Manifold& next = *structure_.next_state;
    next.Integrate(origin_, step, next_state);
    if (jacobian == nullptr) return;
    // The inverse of the derivative of the step with respect to its end.
    const Index n = next.tangent_size();
    Eigen::MatrixXd from(n, n), to(n, n);
    next.DifferenceJacobians(origin_, next_state, from, to);
    jacobian->dense() =
        to.inverse() * 0.3 * dynamics_.Jacobian(w_) * Points(at);
  }

  void LagrangianHessian(const StagePoint& at, const StageMultipliers& weights,
                         MatrixRef hessian) override {
    CheckCache(at);
    Eigen::MatrixXd sum = weights.cost_scale * cost_.quadratic[0];
    Eigen::VectorXd gradient =
        weights.cost_scale * cost_.Jacobian(w_).transpose();
    for (Index i = 0; i < weights.dynamics.size(); ++i) {
      sum += 0.3 * weights.dynamics[i] * dynamics_.quadratic[i];
    }
    if (weights.dynamics.size() > 0) {
      gradient += 0.3 * dynamics_.Jacobian(w_).transpose() * weights.dynamics;
    }
    for (Index i = 0; i < weights.constraints.size(); ++i) {
      sum += weights.constraints[i] * constraints_.quadratic[i];
    }
    if (weights.constraints.size() > 0) {
      gradient += constraints_.Jacobian(w_).transpose() * weights.constraints;
    }
    const Eigen::MatrixXd points = Points(at);
    hessian.dense() = points.transpose() * sum * points;
    const Index nx = structure_.state->tangent_size();
    structure_.state->AddIntegrateHessian(at.x, gradient.head(at.x.size()),
                                          hessian.Block(0, 0, nx, nx));
  }

  void ResidualHessian(const StagePoint& at, const ConstVectorRef& weights,
                       MatrixRef hessian) override {
    CheckCache(at);
    Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(w_.size(), w_.size());
    for (Index i = 0; i < weights.size(); ++i) {
      sum += weights[i] * residuals_.quadratic[i];
    }
    const Eigen::VectorXd gradient =
        residuals_.Jacobian(w_).transpose() * weights;
    const Eigen::MatrixXd points = Points(at);
    hessian.dense() = points.transpose() * sum * points;
    const Index nx = structure_.state->tangent_size();
    structure_.state->AddIntegrateHessian(at.x, gradient.head(at.x.size()),
                                          hessian.Block(0, 0, nx, nx));
  }

  std::unique_ptr<Stage> Clone() const override {
    return std::make_unique<RandomStage>(*this);
  }

  int new_points = 0;
  int dynamics_calls = 0;

 private:
  // d w / d step.
  Eigen::MatrixXd Points(const StagePoint& at) const {
    const Index nx = structure_.state->tangent_size();
    const Index rest = at.u.size() + at.parameters.size();
    Eigen::MatrixXd points =
        Eigen::MatrixXd::Zero(at.x.size() + rest, nx + rest);
    structure_.state->IntegrateJacobian(
        at.x, MatrixRef(points).Block(0, 0, at.x.size(), nx));
    points.bottomRightCorner(rest, rest).setIdentity();
    return points;
  }

  // Fails if NewPoint was not called for this point.
  void CheckCache(const StagePoint& at) const {
    Eigen::VectorXd w(at.x.size() + at.u.size() + at.parameters.size());
    w << at.x, at.u, at.parameters;
    eigen_assert(w == w_);
  }

  StageStructure structure_;
  QuadraticFunctions cost_, residuals_, constraints_, dynamics_;
  Eigen::VectorXd origin_;
  Eigen::VectorXd w_;
};

struct IrregularOptions {
  bool rotations = true;  // Some states are poses.
  Index parameters = 2;
};

// Four stages with different numbers of states, controls, constraints and
// residuals, several losses, bounds, and a first state that is partly free.
inline OcpProblem MakeIrregularProblem(const IrregularOptions& options = {}) {
  const auto pose =
      options.rotations
          ? Product({Euclidean(1), UnitQuaternion(), Euclidean(2)})
          : Euclidean(6);
  const Index p = options.parameters;
  Eigen::VectorXd initial =
      Eigen::VectorXd::LinSpaced(pose->point_size(), 0, 1);
  if (options.rotations) initial.segment(1, 4).setConstant(0.5);
  RandomStage first({pose,
                     Euclidean(3),
                     2,
                     p,
                     {1, 2},
                     {{"track", 3, LeastSquares{.weight = 2.0}},
                      {"robust", 2, Cauchy{.delta = 0.7, .weight = 1.5}}}},
                    1);
  RandomStage second({Euclidean(3), pose, 1, p, {}, {}}, 2);
  RandomStage third(
      {pose, pose, 3, p, {2}, {{"huber", 2, Huber{.delta = 0.1}}}}, 3);
  RandomStage last({pose, nullptr, 0, p, {1, 1}, {{"goal", 4, {}}}}, 4);
  const Index points = pose->point_size();
  first.mutable_structure().x_lower.setConstant(points, -kInfinity);
  first.mutable_structure().x_lower[0] = -3.0;
  first.mutable_structure().x_lower[points - 1] = -2.0;
  third.mutable_structure().u_lower = Eigen::Vector3d(-1.0, -kInfinity, 0.0);
  third.mutable_structure().u_upper = Eigen::Vector3d(1.0, 2.0, kInfinity);
  OcpProblem problem(initial);
  problem.AddStage(first.Clone());
  problem.AddStage(second.Clone());
  problem.AddStage(third.Clone());
  problem.AddStage(last.Clone());
  problem.FreeInitialState({0, 3});
  if (p > 0) {
    problem.SetParameterBounds(
        {.lower = Eigen::VectorXd::Constant(p, -5.0), .upper = kInfinity});
  }
  return problem;
}

// A point near the origin at which every state is valid.
inline Eigen::VectorXd RandomPoint(const OcpProblem& problem, int seed) {
  std::mt19937 random = SeededRandom(seed);
  UniformReal uniform(-0.5, 0.5);
  Trajectory point = problem.MakeTrajectory();
  for (double& value : point.x) value = uniform(random);
  for (Index k = 0; k < problem.num_stages(); ++k) {
    const Manifold& manifold = *problem.stage(k).structure().state;
    if (manifold.is_euclidean()) continue;
    // Moving by nothing gives a valid point.
    point.state(k)[1] += 1.0;
    manifold.Integrate(point.state(k),
                       Eigen::VectorXd::Zero(manifold.tangent_size()),
                       point.state(k));
  }
  return point.x;
}

}  // namespace talweg
