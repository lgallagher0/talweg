// StageBuilder and NlpBuilder, alone and in complete problems.

#include <cmath>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "Eigen/Geometry"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "slop/core/allocation_test_util.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/check_derivatives.h"
#include "slop/problem/evaluator.h"
#include "slop/problem/nlp_builder.h"
#include "slop/problem/ocp_test_problems_test_util.h"
#include "slop/problem/stage_builder.h"

namespace slop {
namespace {

using ::testing::HasSubstr;

template <typename Problem>
std::unique_ptr<Evaluator> Make(Problem problem) {
  auto evaluator = MakeEvaluator(std::move(problem), {});
  EXPECT_TRUE(evaluator.ok()) << evaluator.status();
  (*evaluator)->StartSolve();
  return *std::move(evaluator);
}

void ExpectCorrect(OcpProblem& problem, const Eigen::VectorXd& x) {
  Trajectory at = problem.MakeTrajectory();
  at.x = x;
  const auto errors = CheckDerivatives(problem, at);
  ASSERT_TRUE(errors.ok()) << errors.status();
  EXPECT_TRUE(errors->empty()) << ToString(*errors);
}

void ExpectCorrect(Nlp& problem, const Eigen::VectorXd& x) {
  const auto errors = CheckDerivatives(problem, x);
  ASSERT_TRUE(errors.ok()) << errors.status();
  EXPECT_TRUE(errors->empty()) << ToString(*errors);
}

constexpr double kTimeStep = 0.05;

OcpProblem Pendulum() {
  auto pendulum = [](auto&& x, auto&& u, auto&& next) {
    using std::sin;
    next[1] = x[1] + kTimeStep * (u[0] - 9.81 * sin(x[0]));
    next[0] = x[0] + kTimeStep * next[1];
  };
  auto torque = [](auto&& /*x*/, auto&& u, auto&& out) { out[0] = u[0]; };
  auto upright = [](auto&& x, auto&& /*u*/, auto&& out) {
    out[0] = x[0] - std::numbers::pi;
    out[1] = x[1];
  };
  StageBuilder swing(Euclidean(2), /*num_controls=*/1);
  swing.SetDynamics(Autodiff(2, pendulum));
  swing.AddResidual("effort", Autodiff(1, torque),
                    LeastSquares{.weight = 0.05});
  swing.SetControlBounds({.lower = -5.0, .upper = 5.0});
  StageBuilder goal(Euclidean(2), /*num_controls=*/0);
  goal.AddConstraint("upright", Autodiff(2, upright), Equal(0.0));
  OcpProblem problem(Eigen::Vector2d(0.1, 0.0));
  problem.AddStages(*swing.Build(), 80);
  problem.AddStages(*goal.Build(), 1);
  return problem;
}

TEST(DocExamplesTest, Pendulum) {
  OcpProblem problem = Pendulum();
  const Eigen::VectorXd x = RandomPoint(problem, 1);
  ExpectCorrect(problem, x);
  auto evaluator = Make(std::move(problem));
  EXPECT_EQ(evaluator->info().upper[2], 5.0);
  ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
  // x_1 = theta + h * (omega + h * (u - g sin(theta))).
  const Eigen::MatrixXd j = evaluator->derivatives().jacobian.stage(0);
  EXPECT_NEAR(j(1, 0), -kTimeStep * 9.81 * std::cos(x[0]), 1e-15);
  EXPECT_NEAR(j(0, 2), kTimeStep * kTimeStep, 1e-15);
}

TEST(DocExamplesTest, Nlp) {
  auto f = [](const ConstVectorRef& x) {
    return x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2];
  };
  auto gradient = [](const ConstVectorRef& x, VectorRef out) {
    const double sum = x[0] + x[1] + x[2];
    out << x[3] * (x[0] + sum), x[0] * x[3], x[0] * x[3] + 1.0, x[0] * sum;
  };
  auto product = [](const ConstVectorRef& x, VectorRef out) {
    out[0] = x.prod();
  };
  auto sphere = [](const ConstVectorRef& x, VectorRef out) {
    out[0] = x.squaredNorm();
  };
  auto sphere_jacobian = [](const ConstVectorRef& x, MatrixRef jacobian) {
    jacobian.dense().row(0) = 2.0 * x.transpose();
  };
  const Eigen::VectorXd lower = Eigen::VectorXd::Constant(4, 1.0);
  const Eigen::VectorXd upper = Eigen::VectorXd::Constant(4, 5.0);
  NlpBuilder builder(/*num_variables=*/4);
  builder.SetBounds(lower, upper);
  builder.SetObjective(f, gradient);  // Analytic.
  builder.AddConstraint("product", 1, product, FiniteDifference{},
                        {.lower = 25.0});
  builder.AddConstraint("sphere", 1, sphere, sphere_jacobian, Equal(40.0));
  std::unique_ptr<Nlp> problem = builder.Build();
  const Eigen::VectorXd x = Eigen::Vector4d(1.0, 4.0, 4.5, 1.5);
  ExpectCorrect(*problem, x);
  auto evaluator = Make(std::move(problem));
  EXPECT_FALSE(evaluator->nlp()->structure().hessian.has_value());
  ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
  EXPECT_NEAR(evaluator->derivatives().jacobian.dense()(0, 0), 27.0, 1e-6);
  EXPECT_EQ(evaluator->derivatives().jacobian.dense()(1, 3), 3.0);
  EXPECT_EQ(evaluator->info().row_lower, Eigen::Vector2d(25.0, 40.0));
  EXPECT_EQ(evaluator->info().groups[1].name, "sphere");
}

// ---- The arm ----

struct ForwardKinematics {
  void Compute(const StagePoint& at) {
    ++*calls;
    const double a = at.x[0], b = at.x[0] + at.x[1];
    hand << std::cos(a) + std::cos(b), std::sin(a) + std::sin(b);
    jacobian << -std::sin(a) - std::sin(b), -std::sin(b),  //
        std::cos(a) + std::cos(b), std::cos(b);
  }
  std::shared_ptr<int> calls = std::make_shared<int>(0);
  Eigen::Vector2d hand = Eigen::Vector2d::Zero();
  Eigen::Matrix2d jacobian = Eigen::Matrix2d::Zero();
};

class HandError final : public StageTerm {
 public:
  HandError(Shared<ForwardKinematics> kinematics, const Eigen::Vector2d& target)
      : kinematics_(kinematics), target_(target) {}
  Index size() const override { return 2; }
  void Evaluate(const StagePoint&, const SharedValues& shared, VectorRef values,
                MatrixRef* jacobian) const override {
    values = kinematics_(shared).hand - target_;
    if (jacobian != nullptr) {
      jacobian->dense().leftCols(2) = kinematics_(shared).jacobian;
    }
  }

 private:
  Shared<ForwardKinematics> kinematics_;
  Eigen::Vector2d target_;
};

class Clearance final : public StageTerm {
 public:
  explicit Clearance(Shared<ForwardKinematics> kinematics)
      : kinematics_(kinematics) {}
  Index size() const override { return 1; }
  void Evaluate(const StagePoint&, const SharedValues& shared, VectorRef values,
                MatrixRef* jacobian) const override {
    const ForwardKinematics& k = kinematics_(shared);
    const Eigen::Vector2d d = k.hand - Eigen::Vector2d(0.5, 1.0);
    values[0] = d.squaredNorm();
    if (jacobian != nullptr) {
      jacobian->dense().leftCols(2) = 2.0 * d.transpose() * k.jacobian;
    }
  }

 private:
  Shared<ForwardKinematics> kinematics_;
};

TEST(DocExamplesTest, ArmSharesItsKinematics) {
  const Eigen::VectorXd max_torque = Eigen::Vector2d(3.0, 2.0);
  StageBuilder stage(Euclidean(4), /*num_controls=*/2);
  stage.SetControlBounds({.lower = -max_torque, .upper = max_torque});
  ForwardKinematics shared;
  const std::shared_ptr<int> calls = shared.calls;
  auto kinematics = stage.Share(shared);
  stage.SetDynamics(Autodiff(4, [](auto&& x, auto&& u, auto&& next) {
    for (int i = 0; i < 2; ++i) {
      next[2 + i] = x[2 + i] + 0.1 * u[i] * x[1 - i];
      next[i] = x[i] + 0.1 * next[2 + i];
    }
  }));
  stage.AddResidual(
      "hand", std::make_shared<HandError>(kinematics, Eigen::Vector2d(1, 0)),
      LeastSquares{.weight = 10.0});
  stage.AddConstraint("clearance", std::make_shared<Clearance>(kinematics),
                      {.lower = 0.02}, L1Penalty{.weight = 100.0});
  StageBuilder last(Euclidean(4), 0);
  OcpProblem problem(Eigen::VectorXd::Zero(4));
  problem.AddStages(*stage.Build(), 5);
  problem.AddStages(*last.Build(), 1);
  const Eigen::VectorXd x = RandomPoint(problem, 2);
  ExpectCorrect(problem, x);
  auto evaluator = Make(std::move(problem));
  *calls = 0;
  Values values;
  ASSERT_TRUE(evaluator->EvaluateValues(x, &values));
  ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
  EXPECT_EQ(*calls, 5);
  EXPECT_TRUE(evaluator->info().groups.back().soft.has_value());
}

TEST(StageBuilderTest, SharedValuesBelongToOneBuilder) {
  struct Number {
    void Compute(const StagePoint&) {}
    double value = 1.0;
  };
  struct Text {
    void Compute(const StagePoint&) {}
    std::string value = "one";
  };
  SharedValues numbers, texts;
  const Shared<Number> number = numbers.Share(Number());
  texts.Share(Text());
  EXPECT_EQ(number(numbers).value, 1.0);
  EXPECT_THROW((void)number(texts), std::logic_error);

  StageBuilder one(Euclidean(4), 2), other(Euclidean(4), 2);
  one.Share(ForwardKinematics());
  other.AddConstraint(
      "clearance", std::make_shared<Clearance>(one.Share(ForwardKinematics())),
      {.lower = 0.02});
  other.Share(ForwardKinematics());
  for (int count : {1, 2}) {
    if (count == 2) other.Share(ForwardKinematics());
    OcpProblem problem(Eigen::VectorXd::Zero(4));
    problem.AddStage(other.Build());
    auto evaluator = Make(std::move(problem));
    Values values;
    EXPECT_THROW(
        (void)evaluator->EvaluateValues(Eigen::VectorXd::Zero(6), &values),
        std::logic_error);
  }
}

// ---- Rotations, parameters and every kind of term ----

// A rigid body turned by the control for a time that is a parameter.
OcpProblem RigidBody(bool differences) {
  const auto pose = Product({Euclidean(2), UnitQuaternion(), Euclidean(1)});
  auto dynamics = [](auto&& x, auto&& u, auto&& p, auto&& next) {
    using T = std::decay_t<decltype(next[0])>;
    using std::sin;
    next[0] = x[0] + p[0] * x[1];
    next[1] = x[1] + p[0] * sin(x[2]) * u[1];
    // A step of the Cayley transform, then scaled back to size 1.
    const Eigen::Quaternion<T> q(x[5], x[2], x[3], x[4]);
    const Eigen::Quaternion<T> step(T(1.0), 0.5 * p[0] * u[0],
                                    0.5 * p[0] * u[1], 0.5 * x[6] * p[1]);
    next.segment(2, 4) = (q * step).normalized().coeffs();
    next[6] = x[6] * u[0];
  };
  auto attitude = [](auto&& x, auto&& /*u*/, auto&& out) {
    // The third column of the rotation matrix.
    out[0] = 2.0 * (x[2] * x[4] + x[3] * x[5]);
    out[1] = 2.0 * (x[3] * x[4] - x[2] * x[5]);
    out[2] = 1.0 - 2.0 * (x[2] * x[2] + x[3] * x[3]) - x[6] * x[0];
  };
  auto cost = [](auto&& x, auto&& u, auto&& p, auto&& out) {
    out[0] = p[0] * p[0] * x[3] + u[0] * u[1] * x[2] * x[2];
  };
  StageBuilder stage(pose, 2, 2);
  StageBuilder last(pose, 0, 2);
  if (differences) {
    const auto wrap = [](auto f) {
      return [f](const StagePoint& at, VectorRef out) {
        if constexpr (std::is_invocable_v<decltype(f), const ConstVectorRef&,
                                          const ConstVectorRef&, VectorRef&>) {
          f(at.x, at.u, out);
        } else {
          f(at.x, at.u, at.parameters, out);
        }
      };
    };
    stage.SetDynamics(7, wrap(dynamics), FiniteDifference{});
    stage.AddResidual("attitude", 3, wrap(attitude), FiniteDifference{},
                      Huber{.delta = 0.5});
    stage.AddCost("cost", wrap(cost), FiniteDifference{});
    stage.AddCost("other", Autodiff(1, cost));
    stage.AddConstraint("up", 3, wrap(attitude), FiniteDifference{},
                        {.lower = -0.5});
    last.AddConstraint("up", 3, wrap(attitude), FiniteDifference{},
                       {.lower = -0.5});
  } else {
    stage.SetDynamics(Autodiff(7, dynamics));
    stage.AddResidual("attitude", Autodiff(3, attitude), Huber{.delta = 0.5});
    stage.AddCost("cost", Autodiff(1, cost));
    stage.AddCost("other", Autodiff(1, cost));
    stage.AddConstraint("up", Autodiff(3, attitude), {.lower = -0.5});
    last.AddConstraint("up", Autodiff(3, attitude), {.lower = -0.5});
  }
  Eigen::VectorXd limit = Eigen::VectorXd::Constant(7, 10.0);
  limit.segment(2, 4).setConstant(kInfinity);
  stage.SetStateBounds({.lower = -limit, .upper = limit});
  Eigen::VectorXd initial = Eigen::VectorXd::Zero(7);
  initial[5] = 1.0;
  OcpProblem problem(initial);
  problem.AddStages(*stage.Build(), 3);
  problem.AddStages(*last.Build(), 1);
  return problem;
}

TEST(StageBuilderTest, RotationsWithEverySource) {
  OcpProblem exact_problem = RigidBody(false);
  OcpProblem rough_problem = RigidBody(true);
  const Eigen::VectorXd x = RandomPoint(exact_problem, 5);
  ExpectCorrect(exact_problem, x);
  auto exact = Make(std::move(exact_problem));
  auto rough = Make(std::move(rough_problem));
  EXPECT_EQ(exact->counts().finite_difference_probes, 0);
  ASSERT_TRUE(exact->EvaluateDerivatives(x));
  ASSERT_TRUE(rough->EvaluateDerivatives(x));
  EXPECT_LT((exact->derivatives().jacobian.ToDense() -
             rough->derivatives().jacobian.ToDense())
                .norm(),
            1e-8);
  EXPECT_LT(
      (exact->derivatives().gradient - rough->derivatives().gradient).norm(),
      1e-8);
  // The gap's Jacobian is not -I away from a feasible point.
  EXPECT_GT((exact->derivatives().jacobian.next_state(0) +
             Eigen::MatrixXd::Identity(6, 6))
                .norm(),
            1e-2);
  const Eigen::VectorXd w =
      Eigen::VectorXd::LinSpaced(exact->info().num_rows, -1.0, 1.0);
  // Residuals given as plain functions stay with Gauss-Newton.
  ASSERT_TRUE(exact->EvaluateHessian({.residuals = false}, w));
  ASSERT_TRUE(rough->EvaluateHessian({}, w));
  EXPECT_LT((exact->hessian().ToDense() - rough->hessian().ToDense()).norm(),
            5e-3);
  const Eigen::MatrixXd gauss_newton = exact->hessian().ToDense();
  ASSERT_TRUE(exact->EvaluateHessian({}, w));
  EXPECT_GT((exact->hessian().ToDense() - gauss_newton).norm(), 0.1);
  EXPECT_EQ(exact->counts().finite_difference_probes, 0);
}

void ExpectNoAllocation(Evaluator& evaluator, Index state_size,
                        const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
  const Eigen::VectorXd w = Eigen::VectorXd::Ones(evaluator.info().num_rows);
  Values values;
  values.rows.resize(w.size());
  Eigen::VectorXd next = a.head(state_size);
  // Autodiff keeps its memory after the first use by a thread.
  ASSERT_TRUE(evaluator.EvaluateDerivatives(b));
  ASSERT_TRUE(evaluator.EvaluateHessian({}, w));
  AllowEigenAllocation(false);
  const bool ok = evaluator.PredictNextState(0, a, next) &&
                  evaluator.EvaluateValues(a, &values) &&
                  evaluator.EvaluateDerivatives(a) &&
                  evaluator.EvaluateHessian({}, w);
  AllowEigenAllocation(true);
  EXPECT_TRUE(ok);
}

TEST(StageBuilderTest, EvaluationDoesNotAllocate) {
  OcpProblem pendulum = Pendulum();
  const Eigen::VectorXd a = RandomPoint(pendulum, 1);
  const Eigen::VectorXd b = RandomPoint(pendulum, 2);
  ExpectNoAllocation(*Make(std::move(pendulum)), 2, a, b);
  for (bool differences : {false, true}) {
    SCOPED_TRACE(differences);
    OcpProblem body = RigidBody(differences);
    const Eigen::VectorXd c = RandomPoint(body, 1);
    const Eigen::VectorXd d = RandomPoint(body, 2);
    ExpectNoAllocation(*Make(std::move(body)), 7, c, d);
  }
}

TEST(StageBuilderTest, TermsWithoutAHessianGetOne) {
  StageBuilder stage(Euclidean(4), 0);
  auto kinematics = stage.Share(ForwardKinematics());
  stage.AddConstraint("clearance", std::make_shared<Clearance>(kinematics),
                      {.lower = 0.02});
  OcpProblem problem(Eigen::VectorXd::Zero(4));
  problem.AddStages(*stage.Build(), 1);
  auto evaluator = Make(std::move(problem));
  const Eigen::VectorXd x = Eigen::Vector4d(0.3, 0.8, 0.0, 0.0);
  ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
  ASSERT_TRUE(evaluator->EvaluateHessian({}, Eigen::VectorXd::Ones(5)));
  EXPECT_GT(evaluator->hessian().ToDense().norm(), 0.1);
  EXPECT_GT(evaluator->counts().finite_difference_probes, 0);
}

TEST(StageBuilderTest, ExplainsMistakes) {
  auto one = [](auto&& x, auto&& /*u*/, auto&& out) { out[0] = x[0]; };
  const auto message = [](const StageBuilder& builder) {
    return std::string(builder.Build()->Validate().message());
  };
  StageBuilder a(Euclidean(2), 1);
  a.SetDynamics(Autodiff(1, one));
  EXPECT_THAT(message(a), HasSubstr("next state have size 2"));
  StageBuilder b(Euclidean(2), 1);
  b.AddConstraint("c", Autodiff(1, one),
                  {.lower = Eigen::VectorXd(Eigen::Vector2d(0, 0))});
  EXPECT_THAT(message(b), HasSubstr("Constraint c"));
  StageBuilder c(Euclidean(2), 1);
  c.AddCost("fuel", Autodiff(2, one));
  EXPECT_THAT(message(c), HasSubstr("fuel must have size 1"));
  StageBuilder d(Euclidean(2), 1);
  d.AddResidual("r", nullptr);
  EXPECT_THAT(message(d), HasSubstr("Residual r is null"));
  StageBuilder f(Euclidean(2), 1);
  f.AddConstraint("c", Autodiff(-1, one), Equal(0.0));
  EXPECT_THAT(message(f), HasSubstr("negative size"));
  StageBuilder e(UnitQuaternion(), 1);
  e.SetStateBounds({.lower = Eigen::VectorXd(Eigen::Vector4d(0, 0, 0, 0))});
  OcpProblem problem(Eigen::Vector4d(0, 0, 0, 1));
  problem.AddStages(*e.Build(), 1);
  EXPECT_THAT(problem.Validate().message(), HasSubstr("not flat"));
  // One number is no different.
  StageBuilder g(UnitQuaternion(), 1);
  g.SetStateBounds({.lower = 0.0});
  OcpProblem same(Eigen::Vector4d(0, 0, 0, 1));
  same.AddStages(*g.Build(), 1);
  EXPECT_EQ(same.Validate().message(), problem.Validate().message());
}

TEST(NlpBuilderTest, QuaternionsCannotHaveBounds) {
  const auto message = [](Bounds bounds) {
    NlpBuilder builder;
    builder.AddVariables(UnitQuaternion(), bounds);
    return std::string(MakeEvaluator(builder.Build(), {}).status().message());
  };
  EXPECT_THAT(message({.lower = 0.0}), HasSubstr("not a flat coordinate"));
  EXPECT_EQ(message({.lower = Eigen::VectorXd(Eigen::Vector4d::Zero())}),
            message({.lower = 0.0}));
}

// ---- Blocks ----

TEST(NlpBuilderTest, BlocksWithRotations) {
  // Two poses that see two points, as in bundle adjustment.
  auto seen = [](auto&& pose, auto&& point, auto&& out) {
    using T = std::decay_t<decltype(out[0])>;
    const Eigen::Quaternion<T> q(pose[6], pose[3], pose[4], pose[5]);
    const Eigen::Matrix<T, 3, 1> local =
        q.conjugate() * Eigen::Matrix<T, 3, 1>(point - pose.head(3));
    out[0] = local[0] / (local[2] + 5.0) - 0.1;
    out[1] = local[1] / (local[2] + 5.0) + 0.2;
  };
  auto height = [](auto&& pose, auto&& out) {
    out[0] = pose[2] * pose[2] + pose[3] * pose[4];
  };
  auto apart = [](auto&& a, auto&& b, auto&& out) {
    out[0] = (a - b).squaredNorm();
  };
  NlpBuilder builder;
  // Blocks are used in an order that differs from that of the variables.
  const BlockId point_a = builder.AddVariables(3, {.lower = -9.0});
  const auto pose = Product({Euclidean(3), UnitQuaternion()});
  const BlockId pose_a = builder.AddVariables(
      pose, {.upper = Eigen::Vector<double, 7>(
                 7.0, 7.0, 7.0, kInfinity, kInfinity, kInfinity, kInfinity)});
  const BlockId pose_b = builder.AddVariables(pose);
  const BlockId point_b = builder.AddVariables(3);
  int k = 0;
  for (BlockId a : {pose_a, pose_b}) {
    for (BlockId b : {point_a, point_b}) {
      builder.AddResidual("seen " + std::to_string(k++), Autodiff(2, seen),
                          Huber{.delta = 0.05}, {a, b});
    }
  }
  builder.AddObjective("height", Autodiff(1, height), {pose_b});
  builder.AddObjective("apart", Autodiff(1, apart), {point_b, point_a});
  builder.AddConstraint("height", Autodiff(1, height), {.lower = 0.02},
                        {pose_a});
  builder.AddConstraint("near", Autodiff(1, apart), {.upper = 1.0},
                        {point_b, point_a});
  std::unique_ptr<Nlp> problem = builder.Build();
  Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(20, -0.6, 0.9);
  EXPECT_EQ(pose_b.In(x), x.segment(10, 7));
  EXPECT_EQ(point_b.In(x), x.tail(3));
  x.segment(6, 4).normalize();
  x.segment(13, 4).normalize();
  ExpectCorrect(*problem, x);
  auto evaluator = Make(problem->Clone());
  EXPECT_EQ(evaluator->info().num_steps, 18);
  EXPECT_EQ(evaluator->info().upper[3], 7.0);
  EXPECT_EQ(evaluator->info().upper[6], kInfinity);

  // The whole gradient, residuals included.
  ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
  const Eigen::VectorXd gradient = evaluator->derivatives().gradient;
  Values plus, minus;
  Eigen::VectorXd point = x;
  for (Index j = 0; j < 18; ++j) {
    const Eigen::VectorXd dx = 1e-6 * Eigen::VectorXd::Unit(18, j);
    evaluator->Integrate(x, dx, point);
    ASSERT_TRUE(evaluator->EvaluateValues(point, &plus));
    evaluator->Integrate(x, -dx, point);
    ASSERT_TRUE(evaluator->EvaluateValues(point, &minus));
    EXPECT_NEAR(gradient[j], (plus.objective - minus.objective) / 2e-6, 1e-7);
  }
}

TEST(NlpBuilderTest, ConstantBlocksDoNotMove) {
  auto apart = [](auto&& a, auto&& b, auto&& out) {
    out[0] = a[0] - 2.0 * b[0];
    out[1] = a[1] * b[1];
  };
  NlpBuilder builder;
  const BlockId fixed = builder.AddVariables(Constant(2));
  const BlockId free = builder.AddVariables(2);
  const BlockId also_fixed = builder.AddVariables(Constant(2));
  builder.AddResidual("a", Autodiff(2, apart), Huber{}, {free, fixed});
  builder.AddResidual("b", Autodiff(2, apart), {}, {also_fixed, fixed});
  builder.AddConstraint("c", Autodiff(2, apart), {.upper = 5.0}, {fixed, free});
  const auto problem = builder.Build();
  const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(6, 0.5, 2.0);
  ExpectCorrect(*problem, x);
  auto evaluator = Make(problem->Clone());
  EXPECT_EQ(evaluator->info().num_points, 6);
  EXPECT_EQ(evaluator->info().num_steps, 2);
  ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
  ASSERT_TRUE(evaluator->EvaluateHessian({}, Eigen::Vector2d(1.0, 1.0)));
  Eigen::VectorXd moved = x;
  evaluator->Integrate(x, Eigen::Vector2d(1.0, 1.0), moved);
  EXPECT_EQ(moved.head(2), x.head(2));
  EXPECT_EQ(moved.tail(2), x.tail(2));
  EXPECT_EQ(moved[2], x[2] + 1.0);
}

TEST(NlpBuilderTest, FunctionsWithResidualsAndHessians) {
  const auto build = [](bool analytic) {
    NlpBuilder builder(2);
    builder.AddResidual(
        "valley", 1,
        [](const ConstVectorRef& x, VectorRef r) {
          r[0] = 10.0 * (x[1] - x[0] * x[0]);
        },
        [](const ConstVectorRef& x, MatrixRef j) {
          j(0, 0) = -20.0 * x[0];
          j(0, 1) = 10.0;
        });
    builder.SetObjective(
        [](const ConstVectorRef& x) { return x[0] * x[0] * x[0]; },
        FiniteDifference{});
    if (analytic) {
      builder.SetHessian([](const ConstVectorRef& x, double s,
                            const ConstVectorRef&,
                            MatrixRef h) { h(0, 0) += s * 6.0 * x[0]; });
    } else {
      builder.SetHessian(FiniteDifference{});
    }
    return builder.Build();
  };
  const Eigen::VectorXd x = Eigen::Vector2d(0.5, 2.0);
  ExpectCorrect(*build(true), x);
  auto a = Make(build(true));
  auto b = Make(build(false));
  ASSERT_TRUE(a->EvaluateDerivatives(x) && b->EvaluateDerivatives(x));
  const Eigen::VectorXd none;
  ASSERT_TRUE(a->EvaluateHessian({}, none) && b->EvaluateHessian({}, none));
  EXPECT_NEAR(a->hessian().dense()(0, 0), 103.0, 1e-12);
  EXPECT_LT((a->hessian().ToDense() - b->hessian().ToDense()).norm(), 1e-2);
}

TEST(NlpBuilderTest, ExplainsMistakes) {
  auto one = [](auto&& x, auto&& out) { out[0] = x[0]; };
  const auto message = [](const NlpBuilder& builder) {
    return std::string(builder.Build()->Validate().message());
  };
  NlpBuilder mixed(3);
  mixed.AddVariables(2);
  EXPECT_THAT(message(mixed), HasSubstr("construct NlpBuilder without one"));
  NlpBuilder functions;
  functions.SetHessian(FiniteDifference{});
  EXPECT_THAT(message(functions), HasSubstr("SetHessian"));
  NlpBuilder arity;
  const BlockId a = arity.AddVariables(1);
  const BlockId b = arity.AddVariables(1);
  arity.AddConstraint("c", Autodiff(1, one), Equal(0.0), {a, b});
  EXPECT_THAT(message(arity), HasSubstr("was given 2 blocks"));
  NlpBuilder missing;
  missing.AddConstraint("c", Autodiff(1, one), Equal(0.0), {BlockId{4}});
  EXPECT_THAT(message(missing), HasSubstr("block 4"));
  NlpBuilder twice;
  const BlockId c = twice.AddVariables(1);
  auto two = [](auto&& x, auto&& y, auto&& out) { out[0] = x[0] * y[0]; };
  twice.AddObjective("o", Autodiff(1, two), {c, c});
  EXPECT_THAT(message(twice), HasSubstr("twice"));
  NlpBuilder foreign;
  foreign.AddVariables(2);
  foreign.AddConstraint("c", Autodiff(1, one), Equal(0.0), {c});
  EXPECT_THAT(message(foreign), HasSubstr("another NlpBuilder"));
  NlpBuilder negative;
  const BlockId d = negative.AddVariables(1);
  negative.AddResidual("r", Autodiff(-1, one), LeastSquares{}, {d});
  EXPECT_THAT(message(negative), HasSubstr("negative size"));
}

}  // namespace
}  // namespace slop
