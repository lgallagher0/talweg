#include "slop/problem/phase.h"

#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "slop/core/allocation_test_util.h"
#include "slop/core/random_test_util.h"
#include "slop/problem/check_derivatives.h"
#include "slop/problem/integrate.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/stage_builder.h"

namespace slop {
namespace {

using Term = std::shared_ptr<const StageTerm>;
using testing::HasSubstr;

constexpr auto kAcceleration = [](auto&& q, auto&& v, auto&& u, auto&& a) {
  using std::cos, std::sin;
  a[0] = u[0] * cos(q[1]) - 0.3 * v[0] * v[1] + q[0] * u[1];
  a[1] = -2.0 * sin(q[1]) + u[1] * v[0] - 0.1 * v[1];
};
constexpr auto kRate = [](auto&& x, auto&& u, auto&& dx) {
  dx.head(2) = x.tail(2);
  auto a = dx.tail(2);
  kAcceleration(x.head(2), x.tail(2), u, a);
};
constexpr auto kCost = [](auto&& x, auto&& u, auto&& p, auto&& out) {
  out[0] = x[0] * u[1] * u[1] + x[2] * x[3] * p[1] + 1.0;
};
constexpr auto kTracking = [](auto&& x, auto&& u, auto&& out) {
  using std::sin;
  out[0] = x[0] * x[1] - 1.0;
  out[1] = u[0] + sin(x[3]);
};
constexpr auto kLimit = [](auto&& x, auto&& u, auto&& p, auto&& out) {
  out[0] = x[0] * x[0] + x[1] * u[0];
  out[1] = p[1] * x[3];
};

// Four states, two controls, two parameters, and every kind of function.
Phase Everything(bool is_acceleration, const Loss& loss) {
  Phase phase(Euclidean(4), 2, 2);
  if (is_acceleration) {
    phase.SetAcceleration(Autodiff(2, kAcceleration));
  } else {
    phase.SetRate(Autodiff(4, kRate));
  }
  phase.AddCost("cost", Autodiff(1, kCost));
  phase.AddResidual("tracking", Autodiff(2, kTracking), loss);
  phase.AddConstraint("limit", Autodiff(2, kLimit), {.upper = 1.0});
  phase.SetStateBounds(
      {.lower = Eigen::Vector4d(-5.0, -kInfinity, -kInfinity, -6.0),
       .upper = Eigen::Vector4d(kInfinity, kInfinity, kInfinity, 6.0)});
  phase.SetControlBounds({.lower = -3.0, .upper = 3.0});
  return phase;
}

OcpProblem ProblemOf(const Phase& phase, const Grid& grid) {
  OcpProblem problem(Eigen::VectorXd::Constant(4, 0.5));
  phase.AddStages(grid, &problem);
  problem.AddStages(*StageBuilder(Euclidean(4), 0, 2).Build(), 1);
  return problem;
}

Trajectory RandomTrajectory(const OcpProblem& problem) {
  Trajectory at = problem.MakeTrajectory();
  std::mt19937 random = SeededRandom(3);
  const UniformReal uniform(0.2, 1.0);
  for (double& value : at.x) value = uniform(random);
  return at;
}

TEST(PhaseTest, DerivativesAgreeWithDifferences) {
  for (Scheme scheme : {Scheme::kEuler, Scheme::kSemiImplicitEuler,
                        Scheme::kHeun, Scheme::kRk4, Scheme::kRadau5}) {
    for (const StepLength& duration :
         {StepLength(0.7), StepLength::Parameter(0, 0.9)}) {
      for (const auto& [steps, points] : {std::pair(1, 0), std::pair(4, 0),
                                          std::pair(4, 2), std::pair(4, 1)}) {
        SCOPED_TRACE(testing::Message()
                     << "scheme " << static_cast<int>(scheme) << ", variable "
                     << duration.is_variable() << ", steps " << steps
                     << ", points " << points);
        const Loss loss = duration.is_variable()
                              ? Loss(LeastSquares{.weight = 0.5})
                              : Loss(Huber{.delta = 0.3, .weight = 0.5});
        OcpProblem problem =
            ProblemOf(Everything(scheme == Scheme::kSemiImplicitEuler, loss),
                      {.intervals = 2,
                       .duration = duration,
                       .spacing = {1.0, 2.0},
                       .scheme = scheme,
                       .steps = steps,
                       .points = points});
        const auto errors =
            CheckDerivatives(problem, RandomTrajectory(problem));
        ASSERT_TRUE(errors.ok()) << errors.status();
        EXPECT_TRUE(errors->empty()) << ToString(*errors);
      }
    }
  }
}

struct Values {
  double cost = 0.0;
  Eigen::VectorXd residuals, constraints, next;
};
Values Evaluate(Stage& stage, const Eigen::VectorXd& x,
                const Eigen::VectorXd& u, const Eigen::VectorXd& p) {
  const StageStructure& s = stage.structure();
  Index residuals = 0, constraints = 0;
  for (const ResidualGroup& group : s.residuals) residuals += group.size;
  for (const ConstraintGroup& group : s.constraints) {
    constraints += group.lower.size();
  }
  Values v = {0.0, Eigen::VectorXd(residuals), Eigen::VectorXd(constraints),
              Eigen::VectorXd(s.next_state->point_size())};
  const StagePoint at = {0, x, u, p};
  stage.NewPoint(at);
  v.cost = stage.Cost(at, nullptr);
  stage.Residuals(at, v.residuals, nullptr);
  stage.Constraints(at, v.constraints, nullptr);
  stage.Dynamics(at, v.next, nullptr);
  return v;
}

TEST(PhaseTest, RotatingBody) {
  const auto state = Product({UnitQuaternion(), Euclidean(3)});
  Eigen::VectorXd initial(7);
  initial << Eigen::Vector4d(0.1, 0.3, -0.2, 1.0).normalized(), 0.4, -0.2, 0.7;
  for (Scheme scheme : {Scheme::kEuler, Scheme::kSemiImplicitEuler,
                        Scheme::kHeun, Scheme::kRk4, Scheme::kRadau5}) {
    SCOPED_TRACE(static_cast<int>(scheme));
    Phase phase(state, 2, 2);
    phase.SetAcceleration(
        Autodiff(3, [](auto&& q, auto&& v, auto&& u, auto&& a) {
          a[0] = u[0] - v[2] * v[1];
          a[1] = q[3] * v[0] + u[1];
          a[2] = q[2] - v[2];
        }));
    phase.AddCost("cost", Autodiff(1, kCost));
    phase.AddResidual("tracking", Autodiff(2, kTracking));
    phase.AddConstraint("limit", Autodiff(2, kLimit), {.upper = 1.0});
    Eigen::VectorXd upper = Eigen::VectorXd::Constant(7, kInfinity);
    upper[6] = 1.0;
    phase.SetStateBounds({.upper = upper});
    OcpProblem problem(initial);
    phase.AddStages(
        {.duration = StepLength::Parameter(0), .scheme = scheme, .steps = 2},
        &problem);
    problem.AddStage(StageBuilder(state, 0, 2).Build());
    auto guess = problem.MakeTrajectory();
    guess.state(0) = guess.state(1) = initial;
    guess.control(0) << 0.2, -0.1;
    guess.parameters() << 0.5, 0.3;
    const auto errors = CheckDerivatives(problem, guess);
    ASSERT_TRUE(errors.ok()) << errors.status();
    EXPECT_TRUE(errors->empty()) << ToString(*errors);
    const Values v = Evaluate(problem.stage(0), initial, guess.control(0),
                              guess.parameters());
    EXPECT_NEAR(v.next.head(4).norm(), 1, 1e-14);
  }
}

// Phases take turns with the same scratch space.
TEST(PhaseTest, RotationsWithOtherControlsDoNotAllocate) {
  const auto state = Product({UnitQuaternion(), Euclidean(3)});
  const Eigen::VectorXd x = Eigen::VectorXd::Constant(7, 0.5), p;
  for (Scheme scheme : {Scheme::kEuler, Scheme::kSemiImplicitEuler,
                        Scheme::kHeun, Scheme::kRk4, Scheme::kRadau5}) {
    OcpProblem problem(x);
    for (Index num_controls : {1, 4}) {
      Phase phase(state, num_controls);
      phase.SetAcceleration(
          Autodiff(3, [](auto&&, auto&& v, auto&& u, auto&& a) {
            a[0] = u[0] - v[1] * v[2];
            a[1] = v[0];
            a[2] = u[0];
          }));
      phase.AddStages({.duration = 0.1, .scheme = scheme, .steps = 2},
                      &problem);
    }
    const auto evaluate = [&](int k, const Eigen::VectorXd& u,
                              MatrixRef jacobian, VectorRef next) {
      const StagePoint at = {k, x, u, p};
      problem.stage(k).NewPoint(at);
      problem.stage(k).Dynamics(at, next, &jacobian);
    };
    const Eigen::VectorXd few = Eigen::VectorXd::Ones(1),
                          many = Eigen::VectorXd::Ones(4);
    Eigen::MatrixXd narrow(6, 7), wide(6, 10);
    Eigen::VectorXd next(7);
    for (bool allowed : {true, false}) {
      AllowEigenAllocation(allowed);
      evaluate(0, few, narrow, next);
      evaluate(1, many, wide, next);
      evaluate(0, few, narrow, next);
      AllowEigenAllocation(true);
    }
  }
}

// Everything that a stage of three steps contains, written out by hand.
TEST(PhaseTest, CountsAtEveryStep) {
  OcpProblem problem = ProblemOf(Everything(false, LeastSquares{.weight = 0.5}),
                                 {.duration = 0.6, .steps = 3});
  const Eigen::VectorXd x = Eigen::Vector4d(0.3, -0.4, 0.8, 0.5);
  const Eigen::VectorXd u = Eigen::Vector2d(0.7, -0.2);
  const Eigen::VectorXd p = Eigen::Vector2d(0.0, 1.5);
  const Values found = Evaluate(problem.stage(0), x, u, p);

  std::vector<Eigen::VectorXd> states = {x};
  const Term step = Integrate(Autodiff(4, kRate), 0.2);
  for (int i = 0; i < 3; ++i) {
    Eigen::VectorXd next(4);
    step->Evaluate({0, states[i], u, p}, SharedValues(), next, nullptr);
    states.push_back(next);
  }
  EXPECT_LT((found.next - states[3]).norm(), 1e-14);
  const double weights[] = {0.1, 0.2, 0.2, 0.1};
  double cost = 0.0;
  for (int i = 0; i < 4; ++i) {
    Eigen::VectorXd c(1), r(2);
    kCost(states[i], u, p, c);
    kTracking(states[i], u, r);
    cost += weights[i] * c[0];
    EXPECT_LT((found.residuals.segment(2 * i, 2) - r).norm(), 1e-14);
    const Loss& loss = problem.stage(0).structure().residuals[i].loss;
    EXPECT_NEAR(std::get<LeastSquares>(loss).weight, 0.5 * weights[i], 1e-15);
  }
  EXPECT_NEAR(found.cost, cost, 1e-14);
  // The end is not checked: it is the start of the next stage. The state's
  // bounds are rows only inside.
  ASSERT_EQ(found.constraints.size(), 3 * 2 + 2 * 2);
  for (int i = 0; i < 3; ++i) {
    Eigen::VectorXd c(2);
    kLimit(states[i], u, p, c);
    EXPECT_LT((found.constraints.segment(2 * i, 2) - c).norm(), 1e-14);
    if (i == 0) continue;
    EXPECT_NEAR(found.constraints[4 + 2 * i], states[i][0], 1e-14);
    EXPECT_NEAR(found.constraints[5 + 2 * i], states[i][3], 1e-14);
  }
}

// x' = u, with the cost exp(x) per second.
TEST(PhaseTest, OrderOfTheIntegral) {
  const auto error = [](Scheme scheme, int steps) {
    Phase phase(Euclidean(1), 1);
    phase.SetRate(
        Autodiff(1, [](auto&&, auto&& u, auto&& dx) { dx[0] = u[0]; }));
    phase.AddCost("cost", Autodiff(1, [](auto&& x, auto&&, auto&& out) {
                    using std::exp;
                    out[0] = exp(x[0]);
                  }));
    OcpProblem problem(Eigen::VectorXd::Zero(1));
    phase.AddStages({.scheme = scheme, .steps = steps}, &problem);
    const double cost = Evaluate(problem.stage(0), Eigen::VectorXd::Zero(1),
                                 Eigen::VectorXd::Ones(1), Eigen::VectorXd())
                            .cost;
    return std::abs(cost - (std::exp(1.0) - 1.0));
  };
  for (const auto& [scheme, order] :
       {std::pair(Scheme::kEuler, 1.0), std::pair(Scheme::kHeun, 2.0),
        std::pair(Scheme::kRk4, 2.0)}) {
    EXPECT_NEAR(std::log2(error(scheme, 20) / error(scheme, 40)), order, 0.05);
  }
  EXPECT_NEAR(std::log2(error(Scheme::kRadau5, 1) / error(Scheme::kRadau5, 2)),
              5.0, 0.1);
}

TEST(PhaseTest, PhasesFollowEachOther) {
  const Phase phase = Everything(false, LeastSquares{});
  OcpProblem problem(Eigen::VectorXd::Constant(4, 0.5));
  phase.AddStages({.intervals = 5, .duration = 1.0}, &problem);
  phase.AddStages({.intervals = 2, .duration = 3.0, .spacing = {1, 2}},
                  &problem);
  problem.AddStages(*StageBuilder(Euclidean(4), 0, 2).Build(), 1);
  EXPECT_TRUE(problem.Validate().ok()) << problem.Validate();
  ASSERT_EQ(problem.num_stages(), 8);
  // The cost is 1 per second if everything else is 0.
  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(4);
  const double lengths[] = {0.2, 0.2, 0.2, 0.2, 0.2, 1.0, 2.0};
  for (Index k = 0; k < 7; ++k) {
    EXPECT_NEAR(
        Evaluate(problem.stage(k), zero, zero.head(2), zero.head(2)).cost,
        lengths[k], 1e-15);
  }
}

// A model that several terms read, and that counts how often it is computed.
struct Model {
  void Compute(const StagePoint& at) {
    ++*calls;
    state = at.x[0];
    sine = std::sin(state);
    cosine = std::cos(state);
  }
  std::shared_ptr<int> calls;
  double state = 0.0, sine = 0.0, cosine = 0.0;
};
// scale * sin(x) + u.
class ReadsModel final : public StageTerm {
 public:
  ReadsModel(Shared<Model> model, double scale)
      : model_(model), scale_(scale) {}
  Index size() const override { return 1; }
  bool has_hessian() const override { return true; }
  void Evaluate(const StagePoint& at, const SharedValues& shared,
                VectorRef values, MatrixRef* jacobian) const override {
    const Model& model = model_(shared);
    EXPECT_EQ(model.state, at.x[0]);
    values[0] = scale_ * model.sine + at.u[0];
    if (jacobian == nullptr) return;
    (*jacobian)(0, 0) = scale_ * model.cosine;
    (*jacobian)(0, 1) = 1.0;
  }
  void AddHessian(const StagePoint& at, const SharedValues& shared,
                  const ConstVectorRef& weights,
                  MatrixRef hessian) const override {
    EXPECT_EQ(model_(shared).state, at.x[0]);
    hessian(0, 0) -= weights[0] * scale_ * model_(shared).sine;
  }

 private:
  Shared<Model> model_;
  double scale_;
};

TEST(PhaseTest, SharedValuesAreComputedOncePerState) {
  for (Scheme scheme :
       {Scheme::kEuler, Scheme::kHeun, Scheme::kRk4, Scheme::kRadau5}) {
    for (int steps : {1, 5}) {
      SCOPED_TRACE(testing::Message()
                   << static_cast<int>(scheme) << " steps " << steps);
      const auto calls = std::make_shared<int>(0);
      Phase phase(Euclidean(1), 1);
      const Shared<Model> model = phase.Share(Model{calls});
      phase.SetRate(std::make_shared<ReadsModel>(model, -1.0));
      phase.AddCost("cost", std::make_shared<ReadsModel>(model, 2.0));
      phase.AddResidual("residual", std::make_shared<ReadsModel>(model, 3.0));
      phase.AddConstraint("limit", std::make_shared<ReadsModel>(model, 4.0),
                          {.upper = 1.0});
      OcpProblem problem(Eigen::VectorXd::Constant(1, 0.4));
      phase.AddStages({.duration = 0.5, .scheme = scheme, .steps = steps},
                      &problem);
      Stage& stage = problem.stage(0);
      ASSERT_TRUE(stage.Validate().ok()) << stage.Validate();
      *calls = 0;

      // Values, then first and second derivatives at the same point.
      const Eigen::VectorXd x = Eigen::VectorXd::Constant(1, 0.4), u = x, none;
      const StagePoint at = {0, x, u, none};
      const Values v = Evaluate(stage, x, u, none);
      Values again = v;
      Eigen::MatrixXd next = Eigen::MatrixXd::Zero(1, 2),
                      rows = Eigen::MatrixXd::Zero(v.constraints.size(), 2),
                      residuals = Eigen::MatrixXd::Zero(v.residuals.size(), 2),
                      hessian = Eigen::MatrixXd::Zero(2, 2);
      Eigen::VectorXd gradient(2);
      VectorRef gradient_ref = gradient;
      MatrixRef next_ref = next, rows_ref = rows, residuals_ref = residuals;
      stage.Cost(at, &gradient_ref);
      stage.Residuals(at, again.residuals, &residuals_ref);
      stage.Constraints(at, again.constraints, &rows_ref);
      stage.Dynamics(at, again.next, &next_ref);
      const Eigen::VectorXd one = Eigen::VectorXd::Ones(1);
      const Eigen::VectorXd ones = Eigen::VectorXd::Ones(v.constraints.size());
      stage.LagrangianHessian(at, {1.0, one, ones}, hessian);
      stage.ResidualHessian(at, v.residuals, hessian);
      // The integral also counts at the end of the last step of Heun and RK4.
      if (scheme == Scheme::kRadau5) {
        // At the start, and at three points for each try of Newton's method.
        EXPECT_EQ((*calls - 1) % 3, 0);
        EXPECT_LE(*calls, 1 + 3 * 6 * steps);
      } else {
        EXPECT_EQ(*calls, scheme == Scheme::kEuler  ? steps
                          : scheme == Scheme::kHeun ? 2 * steps + 1
                                                    : 4 * steps + 1);
      }

      // A clone has values of its own.
      const std::unique_ptr<Stage> clone = stage.Clone();
      Evaluate(*clone, 2.0 * x, u, none);
      stage.Dynamics(at, again.next, nullptr);
      EXPECT_EQ(again.next, v.next);

      problem.AddStages(*StageBuilder(Euclidean(1), 0).Build(), 1);
      const auto errors = CheckDerivatives(problem, problem.MakeTrajectory());
      ASSERT_TRUE(errors.ok()) << errors.status();
      EXPECT_TRUE(errors->empty()) << ToString(*errors);
    }
  }
}

// Without its Jacobian, the library differentiates across the whole interval.
class OnlyValues final : public StageTerm {
 public:
  explicit OnlyValues(Term term) : term_(std::move(term)) {}
  Index size() const override { return term_->size(); }
  bool has_jacobian() const override { return false; }
  void Evaluate(const StagePoint& at, const SharedValues& shared,
                VectorRef values, MatrixRef*) const override {
    term_->Evaluate(at, shared, values, nullptr);
  }

 private:
  Term term_;
};

TEST(PhaseTest, TermsWithoutDerivatives) {
  const Term rate = Autodiff(4, kRate), limit = Autodiff(2, kLimit);
  for (bool rate_too : {false, true}) {
    SCOPED_TRACE(rate_too);
    Phase phase(Euclidean(4), 2, 2);
    phase.SetRate(rate_too ? std::make_shared<OnlyValues>(rate) : rate);
    phase.AddConstraint("differenced", std::make_shared<OnlyValues>(limit),
                        {.upper = 1.0});
    phase.AddConstraint("exact", limit, {.upper = 1.0});
    phase.AddCost("cost", Autodiff(1, kCost));
    OcpProblem problem = ProblemOf(phase, {.steps = 2});
    ASSERT_TRUE(problem.Validate().ok()) << problem.Validate();
    const StageStructure& s = problem.stage(0).structure();
    const DerivativeSource source = rate_too
                                        ? DerivativeSource::kFiniteDifference
                                        : DerivativeSource::kAnalytic;
    EXPECT_EQ(s.dynamics_jacobian, source);
    EXPECT_EQ(s.cost_gradient, source);
    EXPECT_EQ(s.constraints[0].jacobian, DerivativeSource::kFiniteDifference);
    const auto errors = CheckDerivatives(problem, RandomTrajectory(problem));
    ASSERT_TRUE(errors.ok()) << errors.status();
    EXPECT_TRUE(errors->empty()) << ToString(*errors);
  }
}

TEST(PhaseTest, EvaluatesWithoutAllocation) {
  OcpProblem problem =
      ProblemOf(Everything(false, LeastSquares{}),
                {.duration = StepLength::Parameter(0), .steps = 3});
  Stage& stage = problem.stage(0);
  const Eigen::VectorXd x = Eigen::VectorXd::Constant(4, 0.3), u = x.head(2),
                        p = Eigen::Vector2d(0.5, 1.0);
  const StagePoint at = {0, x, u, p};
  Values v = Evaluate(stage, x, u, p);
  Eigen::MatrixXd next = Eigen::MatrixXd::Zero(4, 8),
                  rows = Eigen::MatrixXd::Zero(v.constraints.size(), 8),
                  residuals = Eigen::MatrixXd::Zero(v.residuals.size(), 8),
                  hessian = Eigen::MatrixXd::Zero(8, 8);
  Eigen::VectorXd gradient(8);
  const Eigen::VectorXd one = Eigen::VectorXd::Ones(4);
  const Eigen::VectorXd ones = Eigen::VectorXd::Ones(v.constraints.size());
  const auto evaluate = [&] {
    VectorRef gradient_ref = gradient;
    MatrixRef next_ref = next, rows_ref = rows, residuals_ref = residuals;
    stage.NewPoint(at);
    stage.Cost(at, nullptr);
    stage.Cost(at, &gradient_ref);
    stage.Residuals(at, v.residuals, &residuals_ref);
    stage.Constraints(at, v.constraints, &rows_ref);
    stage.Dynamics(at, v.next, &next_ref);
    stage.LagrangianHessian(at, {1.0, one, ones}, hessian);
    stage.ResidualHessian(at, v.residuals, hessian);
  };
  evaluate();
  AllowEigenAllocation(false);
  evaluate();
  AllowEigenAllocation(true);
}

TEST(PhaseTest, ExplainsMistakes) {
  const auto message = [](const Phase& phase, const Grid& grid) {
    return std::string(ProblemOf(phase, grid).Validate().message());
  };
  const Phase good = Everything(false, LeastSquares{});
  EXPECT_EQ(message(good, {}), "");
  EXPECT_THAT(message(good, {.steps = 4, .points = 3}), HasSubstr("divide"));
  EXPECT_THAT(message(good, {.steps = 0}), HasSubstr("step"));
  EXPECT_THAT(message(good, {.intervals = 0}), HasSubstr("one interval"));
  EXPECT_THAT(message(good, {.intervals = 3, .spacing = {1.0, 2.0}}),
              HasSubstr("2 lengths for 3 intervals"));
  EXPECT_THAT(message(good, {.intervals = 2, .spacing = {1.0, 0.0}}),
              HasSubstr("positive length"));
  EXPECT_THAT(message(good, {.intervals = 2, .spacing = {-1.0, -3.0}}),
              HasSubstr("positive length"));
  EXPECT_THAT(message(good, {.duration = StepLength::Control(0)}),
              HasSubstr("cannot be a control"));
  EXPECT_THAT(message(good, {.duration = StepLength::Parameter(5)}),
              HasSubstr("parameter"));
  EXPECT_THAT(message(good, {.duration = -1.0}), HasSubstr("positive length"));
  EXPECT_THAT(message(good, {.scheme = Scheme::kSemiImplicitEuler}),
              HasSubstr("cceleration"));
  EXPECT_THAT(message(Everything(false, Huber{}),
                      {.duration = StepLength::Parameter(0)}),
              HasSubstr("LeastSquares"));
  EXPECT_THAT(message(Phase(Euclidean(4), 2, 2), {}), HasSubstr("rate"));

  Phase phase(Euclidean(4), 2, 2);
  phase.SetRate(Autodiff(4, kRate));
  phase.AddConstraint("limit", Autodiff(2, kLimit),
                      {.upper = Eigen::Vector3d::Zero()});
  EXPECT_THAT(message(phase, {.steps = 2}), HasSubstr("limit"));
  // As many bounds as the constraint has rows in all, but not one per entry.
  Phase per_step(Euclidean(4), 2, 2);
  per_step.SetRate(Autodiff(4, kRate));
  per_step.AddConstraint("limit", Autodiff(2, kLimit),
                         {.upper = Eigen::Vector4d::Zero()});
  EXPECT_THAT(message(per_step, {.steps = 2}), HasSubstr("limit"));
  Phase no_cost(Euclidean(4), 2, 2);
  no_cost.SetRate(Autodiff(4, kRate));
  no_cost.AddCost("cost", nullptr);
  EXPECT_THAT(message(no_cost, {}), HasSubstr("cost"));
}

}  // namespace
}  // namespace slop
