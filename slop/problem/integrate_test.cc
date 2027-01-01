#include "slop/problem/integrate.h"

#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "gtest/gtest.h"
#include "slop/core/allocation_test_util.h"
#include "slop/core/random_test_util.h"
#include "slop/problem/check_derivatives.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/stage_builder.h"

namespace slop {
namespace {

using Term = std::shared_ptr<const StageTerm>;

// A damped pendulum on a cart, more or less: nothing cancels.
constexpr auto kAcceleration = [](auto&& q, auto&& v, auto&& u, auto&& a) {
  using std::cos, std::sin;
  a[0] = u[0] * cos(q[1]) - 0.3 * v[0] * v[1] + q[0] * u[1];
  a[1] = -2.0 * sin(q[1]) + u[1] * v[0] - 0.1 * v[1];
};
constexpr auto kRate = [](auto&& x, auto&& u, auto&& dx) {
  dx[0] = x[2];
  dx[1] = x[3];
  auto a = dx.tail(2);
  kAcceleration(x.head(2), x.tail(2), u, a);
};

// The acceleration again, with derivatives of its own.
class OwnDerivatives final : public StageTerm {
 public:
  Index size() const override { return 2; }
  bool has_hessian() const override { return true; }
  void Evaluate(const StagePoint& at, const SharedValues&, VectorRef a,
                MatrixRef* jacobian) const override {
    const auto& x = at.x;
    const auto& u = at.u;
    a[0] = u[0] * std::cos(x[1]) - 0.3 * x[2] * x[3] + x[0] * u[1];
    a[1] = -2.0 * std::sin(x[1]) + u[1] * x[2] - 0.1 * x[3];
    if (jacobian == nullptr) return;
    MatrixRef& j = *jacobian;  // Only what can be nonzero.
    j(0, 0) = u[1];
    j(0, 1) = -u[0] * std::sin(x[1]);
    j(0, 2) = -0.3 * x[3];
    j(0, 3) = -0.3 * x[2];
    j(0, 4) = std::cos(x[1]);
    j(0, 5) = x[0];
    j(1, 1) = -2.0 * std::cos(x[1]);
    j(1, 2) = u[1];
    j(1, 3) = -0.1;
    j(1, 5) = x[2];
  }
  void AddHessian(const StagePoint& at, const SharedValues&,
                  const ConstVectorRef& w, MatrixRef h) const override {
    h(1, 1) +=
        -w[0] * at.u[0] * std::cos(at.x[1]) + 2.0 * w[1] * std::sin(at.x[1]);
    h(3, 2) += -0.3 * w[0];
    h(4, 1) += -w[0] * std::sin(at.x[1]);
    h(5, 0) += w[0];
    h(5, 2) += w[1];
  }
};

struct Result {
  Eigen::VectorXd values;
  Eigen::MatrixXd jacobian;
  Eigen::MatrixXd hessian;
};

// Four states, two controls and one parameter. The weights are 1, -2, 3, ...
Result Evaluate(const StageTerm& term, const Eigen::VectorXd& z) {
  const SharedValues shared;
  const StagePoint at = {0, z.head(4), z.segment(4, 2), z.tail(1)};
  const Index m = term.size();
  Result r = {Eigen::VectorXd(m), Eigen::MatrixXd::Zero(m, 7),
              Eigen::MatrixXd::Zero(7, 7)};
  MatrixRef jacobian = r.jacobian;
  term.Evaluate(at, shared, r.values, &jacobian);
  Eigen::VectorXd only_values(m);
  term.Evaluate(at, shared, only_values, nullptr);
  // Not the same bits: a compiler may round a number's product and sum at once.
  EXPECT_LT((only_values - r.values).lpNorm<Eigen::Infinity>(), 1e-15);
  Eigen::VectorXd w(m);
  for (Index i = 0; i < m; ++i) w[i] = (i % 2 == 0 ? 1.0 : -1.0) * (i + 1.0);
  if (term.has_hessian()) term.AddHessian(at, shared, w, r.hessian);
  return r;
}

Eigen::VectorXd RandomPoint(unsigned seed) {
  std::mt19937 random = SeededRandom(seed);
  const UniformReal uniform(-1.0, 1.0);
  Eigen::VectorXd z(7);
  for (double& value : z) value = uniform(random);
  z[6] = 0.3 + 0.1 * z[6];
  return z;
}

struct Case {
  std::string name;
  Term term;
};

// Every scheme, with fixed and variable step lengths.
std::vector<Case> AllCases() {
  std::vector<Case> cases;
  const StepLength lengths[] = {0.2, StepLength::Parameter(0, 0.7),
                                StepLength::Control(1, 0.5)};
  for (int l = 0; l < 3; ++l) {
    for (int steps : {1, 3}) {
      for (Scheme scheme : {Scheme::kEuler, Scheme::kHeun, Scheme::kRk4,
                            Scheme::kSemiImplicitEuler, Scheme::kRadau5}) {
        const std::string name =
            absl::StrCat("length ", l, ", ", steps, " steps, scheme ",
                         static_cast<int>(scheme));
        cases.push_back({name + ", acceleration",
                         IntegrateAcceleration(Autodiff(2, kAcceleration),
                                               lengths[l], scheme, steps)});
        cases.push_back(
            {name + ", own derivatives",
             IntegrateAcceleration(std::make_shared<OwnDerivatives>(),
                                   lengths[l], scheme, steps)});
        if (scheme == Scheme::kSemiImplicitEuler) continue;
        cases.push_back(
            {name + ", rate",
             Integrate(Autodiff(4, kRate), lengths[l], scheme, steps)});
      }
    }
    cases.push_back({absl::StrCat("length ", l, ", running cost"),
                     RunningCost(Autodiff(1,
                                          [](auto&& x, auto&& u, auto&& out) {
                                            out[0] = x[0] * u[1] * u[1] +
                                                     x[2] * x[3] + 1.0;
                                          }),
                                 lengths[l])});
  }
  return cases;
}

TEST(IntegrateTest, DerivativesAgreeWithDifferences) {
  for (const Case& c : AllCases()) {
    SCOPED_TRACE(c.name);
    for (unsigned seed = 1; seed <= 5; ++seed) {
      const Eigen::VectorXd z = RandomPoint(seed);
      const Result r = Evaluate(*c.term, z);
      Eigen::VectorXd w(r.values.size());
      for (Index i = 0; i < w.size(); ++i) {
        w[i] = (i % 2 == 0 ? 1.0 : -1.0) * (i + 1.0);
      }
      constexpr double kStep = 1e-5;
      for (Index j = 0; j < z.size(); ++j) {
        Eigen::VectorXd moved = z;
        moved[j] = z[j] + kStep;
        const Result plus = Evaluate(*c.term, moved);
        moved[j] = z[j] - kStep;
        const Result minus = Evaluate(*c.term, moved);
        const Eigen::VectorXd first =
            (plus.values - minus.values) / (2.0 * kStep);
        const Eigen::VectorXd second =
            (plus.jacobian - minus.jacobian).transpose() * w / (2.0 * kStep);
        EXPECT_LT((first - r.jacobian.col(j)).norm(), 1e-8) << "column " << j;
        EXPECT_LT((second - r.hessian.col(j)).tail(z.size() - j).norm(), 1e-8)
            << "Hessian column " << j;
        EXPECT_EQ(r.hessian.col(j).head(j).norm(), 0.0);
      }
    }
  }
}

// The whole step written by hand and differentiated by Autodiff.
TEST(IntegrateTest, AgreesWithStepsWrittenByHand) {
  auto semi_implicit = [](auto&& x, auto&& u, auto&& p, auto&& next) {
    auto h = p[0];
    auto a = next.tail(2);
    kAcceleration(x.head(2), x.tail(2), u, a);
    next.tail(2) = x.tail(2) + h * next.tail(2);
    next.head(2) = x.head(2) + h * next.tail(2);
  };
  auto euler = [](auto&& x, auto&& u, auto&& p, auto&& next) {
    kRate(x, u, next);
    next = x + p[0] * next;
  };
  auto rk4 = [](auto&& x, auto&& u, auto&& p, auto&& next) {
    using Vector = Eigen::Matrix<std::decay_t<decltype(next[0])>, 4, 1>;
    const auto h = p[0];
    Vector k1, k2, k3, k4;
    kRate(x, u, k1);
    kRate(Vector(x + 0.5 * h * k1), u, k2);
    kRate(Vector(x + 0.5 * h * k2), u, k3);
    kRate(Vector(x + h * k3), u, k4);
    next = x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
  };
  const StepLength h = StepLength::Parameter(0);
  const std::pair<Term, Term> pairs[] = {
      {Autodiff(4, semi_implicit),
       IntegrateAcceleration(Autodiff(2, kAcceleration), h)},
      {Autodiff(4, euler), Integrate(Autodiff(4, kRate), h, Scheme::kEuler)},
      {Autodiff(4, rk4), Integrate(Autodiff(4, kRate), h)},
      {Autodiff(4, rk4),
       IntegrateAcceleration(Autodiff(2, kAcceleration), h, Scheme::kRk4)},
  };
  for (const auto& [by_hand, term] : pairs) {
    for (unsigned seed = 1; seed <= 20; ++seed) {
      const Eigen::VectorXd z = RandomPoint(seed);
      const Result a = Evaluate(*by_hand, z);
      const Result b = Evaluate(*term, z);
      EXPECT_LT((a.values - b.values).lpNorm<Eigen::Infinity>(), 1e-15);
      EXPECT_LT((a.jacobian - b.jacobian).lpNorm<Eigen::Infinity>(), 2e-15);
      EXPECT_LT((a.hessian - b.hessian).lpNorm<Eigen::Infinity>(), 1e-14);
    }
  }
}

// q'' = -q + u, from (1, 0) over one second.
double ErrorOfOscillator(Scheme scheme, int steps) {
  const Term term = IntegrateAcceleration(
      Autodiff(
          1, [](auto&& q, auto&&, auto&& u, auto&& a) { a[0] = u[0] - q[0]; }),
      1.0, scheme, steps);
  const Eigen::Vector2d x(1.0, 0.0);
  const Eigen::VectorXd u = Eigen::VectorXd::Constant(1, 0.4);
  Eigen::Vector2d next;
  term->Evaluate({0, x, u, Eigen::VectorXd()}, SharedValues(), next, nullptr);
  const Eigen::Vector2d exact(0.4 + 0.6 * std::cos(1.0), -0.6 * std::sin(1.0));
  return (next - exact).norm();
}

TEST(IntegrateTest, OrderOfAccuracy) {
  const std::pair<Scheme, double> orders[] = {{Scheme::kEuler, 1.0},
                                              {Scheme::kSemiImplicitEuler, 1.0},
                                              {Scheme::kHeun, 2.0},
                                              {Scheme::kRk4, 4.0}};
  for (const auto& [scheme, order] : orders) {
    const double found = std::log2(ErrorOfOscillator(scheme, 20) /
                                   ErrorOfOscillator(scheme, 40));
    EXPECT_NEAR(found, order, 0.1) << static_cast<int>(scheme);
  }
  // With more steps, rounding is all that is left.
  EXPECT_NEAR(std::log2(ErrorOfOscillator(Scheme::kRadau5, 2) /
                        ErrorOfOscillator(Scheme::kRadau5, 4)),
              5.0, 0.1);
}

// x' = 1000 (u - x), a step of a hundred time constants.
TEST(IntegrateTest, RadauDampsWhatIsFast) {
  const auto rate = Autodiff(
      1, [](auto&& x, auto&& u, auto&& dx) { dx[0] = 1000.0 * (u[0] - x[0]); });
  const Eigen::VectorXd x = Eigen::VectorXd::Constant(1, 5.0),
                        u = Eigen::VectorXd::Constant(1, 2.0), none;
  Eigen::VectorXd next(1);
  Integrate(rate, 0.1, Scheme::kRadau5)
      ->Evaluate({0, x, u, none}, SharedValues(), next, nullptr);
  EXPECT_NEAR(next[0], 2.0, 0.1);
  Integrate(rate, 0.1)->Evaluate({0, x, u, none}, SharedValues(), next,
                                 nullptr);
  EXPECT_GT(std::abs(next[0]), 1e6);
}

// x' = x^2 + 1 from 0 reaches infinity after 1.57 s.
TEST(IntegrateTest, RadauSaysThatThereIsNoSolution) {
  const auto rate = Autodiff(
      1, [](auto&& x, auto&&, auto&& dx) { dx[0] = x[0] * x[0] + 1.0; });
  const Eigen::VectorXd x = Eigen::VectorXd::Zero(1), none;
  for (const auto& [h, solvable] : {std::pair(0.5, true), {10.0, false}}) {
    const Term step = Integrate(rate, h, Scheme::kRadau5, 2);
    Eigen::VectorXd next(1);
    Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(1, 1);
    MatrixRef ref = jacobian;
    step->Evaluate({0, x, none, none}, SharedValues(), next, &ref);
    EXPECT_EQ(std::isfinite(next[0]), solvable) << next[0];
    if (solvable) EXPECT_NEAR(next[0], std::tan(h), 1e-5);
  }
}

TEST(IntegrateTest, EvaluatesWithoutAllocation) {
  const Eigen::VectorXd z = RandomPoint(1);
  const Eigen::VectorXd x = z.head(4), u = z.segment(4, 2), p = z.tail(1);
  const SharedValues shared;
  for (const Case& c : AllCases()) {
    SCOPED_TRACE(c.name);
    const Index m = c.term->size();
    Eigen::VectorXd values(m), w = Eigen::VectorXd::Ones(m);
    Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(m, 7);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(7, 7);
    const auto evaluate = [&] {
      MatrixRef ref = jacobian;
      c.term->Evaluate({0, x, u, p}, shared, values, nullptr);
      c.term->Evaluate({0, x, u, p}, shared, values, &ref);
      c.term->AddHessian({0, x, u, p}, shared, w, hessian);
    };
    evaluate();  // Each thread allocates its memory once.
    AllowEigenAllocation(false);
    evaluate();
    AllowEigenAllocation(true);
  }
}

// Through the builder, on several stages and with bounds.
TEST(IntegrateTest, CheckDerivativesFindsNothing) {
  StageBuilder stage(Euclidean(4), 2, 1);
  const StepLength h = StepLength::Parameter(0, 0.25);
  stage.SetDynamics(IntegrateAcceleration(Autodiff(2, kAcceleration), h));
  stage.AddCost("effort", RunningCost(Autodiff(1,
                                               [](auto&&, auto&& u, auto&& c) {
                                                 c[0] = u.squaredNorm();
                                               }),
                                      h));
  OcpProblem problem(Eigen::VectorXd::Constant(4, 0.5));
  problem.AddStages(*stage.Build(), 3);
  problem.AddStages(*StageBuilder(Euclidean(4), 0, 1).Build(), 1);
  Trajectory at = problem.MakeTrajectory();
  std::mt19937 random = SeededRandom(3);
  const UniformReal uniform(0.2, 1.0);
  for (double& value : at.x) value = uniform(random);
  const auto errors = CheckDerivatives(problem, at);
  ASSERT_TRUE(errors.ok()) << errors.status();
  EXPECT_TRUE(errors->empty()) << ToString(*errors);
}

// q(t) = Rx(t) Ry(t) has body angular velocity (cos t, 1, sin t).
TEST(IntegrateTest, ChangingRotationAxis) {
  const auto state = Product({UnitQuaternion(), Euclidean(1)});
  const Eigen::VectorXd initial = Eigen::VectorXd::Unit(5, 3);
  const auto rate = Autodiff(4, [](auto&& x, auto&& u, auto&& dx) {
    using std::cos, std::sin;
    dx[0] = cos(x[4]);
    dx[1] = u[0];
    dx[2] = sin(x[4]);
    dx[3] = u[0];
  });
  const Eigen::Vector2d u(1.0, 1.0);
  const Eigen::VectorXd p;
  const double c = std::cos(0.5), s = std::sin(0.5);
  Eigen::VectorXd expected(5);
  expected << c * s, c * s, s * s, c * c, 1.0;
  for (Scheme scheme :
       {Scheme::kEuler, Scheme::kHeun, Scheme::kRk4, Scheme::kRadau5}) {
    const auto error = [&](int steps) {
      StageBuilder builder(state, 2);
      builder.SetDynamics(
          Integrate(rate, StepLength::Control(1), scheme, steps));
      auto stage = builder.Build();
      EXPECT_TRUE(stage->Validate().ok());
      const StagePoint at{0, initial, u, p};
      stage->NewPoint(at);
      Eigen::VectorXd next(5);
      Eigen::MatrixXd jacobian(4, 6);
      MatrixRef ref = jacobian;
      stage->Dynamics(at, next, &ref);
      AllowEigenAllocation(false);
      stage->Dynamics(at, next, &ref);
      AllowEigenAllocation(true);
      EXPECT_NEAR(jacobian(3, 5), 1.0, 1e-12);
      EXPECT_NEAR(next.head(4).norm(), 1.0, 1e-14);
      return (next - expected).norm();
    };
    const double ratio = error(4) / error(8);
    const int order = scheme == Scheme::kEuler  ? 1
                      : scheme == Scheme::kHeun ? 2
                      : scheme == Scheme::kRk4  ? 4
                                                : 5;
    EXPECT_NEAR(std::log2(ratio), order, 0.2);
  }
}

TEST(IntegrateTest, SemiImplicitRotationUsesUpdatedVelocity) {
  const auto state = Product({UnitQuaternion(), Euclidean(3)});
  StageBuilder builder(state, 3);
  builder.SetDynamics(IntegrateAcceleration(
      Autodiff(3, [](auto&&, auto&&, auto&& u, auto&& a) { a = u; }), 0.5));
  auto stage = builder.Build();
  ASSERT_TRUE(stage->Validate().ok());
  const Eigen::VectorXd initial = Eigen::VectorXd::Unit(7, 3), p;
  const Eigen::Vector3d u(0.0, 0.0, 2.0);
  const StagePoint at{0, initial, u, p};
  stage->NewPoint(at);
  Eigen::VectorXd next(7);
  stage->Dynamics(at, next, nullptr);
  EXPECT_NEAR(next[2], std::sin(0.25), 1e-14);
  EXPECT_NEAR(next[3], std::cos(0.25), 1e-14);
  EXPECT_DOUBLE_EQ(next[6], 1.0);
}

// The roundoff of a large coordinate must not keep Newton's method from ending.
TEST(IntegrateTest, RadauWithALargeCoordinateBesideARotation) {
  const auto state = Product({UnitQuaternion(), Euclidean(1)});
  const auto rate = Autodiff(4, [](auto&& x, auto&& u, auto&& dx) {
    dx[0] = dx[1] = 0.0 * u[0];
    dx[2] = u[0];
    dx[3] = 1e3 * (1e8 + u[0] - x[4]);
  });
  StageBuilder builder(state, 1);
  builder.SetDynamics(Integrate(rate, 0.1, Scheme::kRadau5, 2));
  auto stage = builder.Build();
  ASSERT_TRUE(stage->Validate().ok());
  Eigen::VectorXd initial = Eigen::VectorXd::Unit(5, 3), next(5);
  initial[4] = 1e8 + 0.3;
  const Eigen::VectorXd u = Eigen::VectorXd::Constant(1, 0.7), p;
  const StagePoint at{0, initial, u, p};
  stage->NewPoint(at);
  stage->Dynamics(at, next, nullptr);
  EXPECT_NEAR(next[2], std::sin(0.035), 1e-12);
  EXPECT_NEAR(next[4], 1e8 + 0.7, 1e-3);
}

class NoJacobian final : public StageTerm {
 public:
  Index size() const override { return 4; }
  bool has_jacobian() const override { return false; }
  void Evaluate(const StagePoint&, const SharedValues&, VectorRef,
                MatrixRef*) const override {}
};

TEST(IntegrateTest, MistakesAreReported) {
  const auto message = [](const Term& term,
                          std::shared_ptr<const Manifold> state =
                              Euclidean(4)) {
    StageBuilder stage(std::move(state), 2, 1);
    stage.SetDynamics(term);
    return std::string(stage.Build()->Validate().message());
  };
  const auto rate = Autodiff(4, kRate);
  const auto half = Autodiff(2, [](auto&&, auto&&, auto&&) {});
  EXPECT_EQ(message(Integrate(rate, 0.1)), "");
  EXPECT_NE(
      message(Integrate(half, 0.1)).find("does not fit a state of size 4"),
      std::string::npos);
  EXPECT_NE(message(Integrate(rate, 0.1, Scheme::kRk4, 0)).find("positive"),
            std::string::npos);
  EXPECT_NE(message(Integrate(rate, 0.1, Scheme::kSemiImplicitEuler))
                .find("IntegrateAcceleration"),
            std::string::npos);
  EXPECT_NE(message(Integrate(rate, StepLength::Parameter(1)))
                .find("parameter 1, but the stage has 1"),
            std::string::npos);
  EXPECT_NE(message(Integrate(rate, 0.1), UnitQuaternion()).find("size 3"),
            std::string::npos);
  EXPECT_NE(
      message(Integrate(std::make_shared<NoJacobian>(), 0.1, Scheme::kRadau5))
          .find("Jacobian"),
      std::string::npos);
  const auto acceleration = Autodiff(3, [](auto&&, auto&&, auto&&, auto&&) {});
  EXPECT_NE(message(IntegrateAcceleration(acceleration, 0.1),
                    Product({Euclidean(3), UnitQuaternion()}))
                .find("velocity"),
            std::string::npos);
  EXPECT_NE(message(Integrate(nullptr, 0.1)).find("null"), std::string::npos);
  // Only SetDynamics tells the integrator what the manifold is.
  StageBuilder other(UnitQuaternion(), 1);
  other.AddConstraint(
      "next", Integrate(Autodiff(3, [](auto&&, auto&&, auto&&) {}), 0.1),
      Equal(0.0));
  EXPECT_NE(
      std::string(other.Build()->Validate().message()).find("SetDynamics"),
      std::string::npos);
}

struct Twice {
  void Compute(const StagePoint& at) { value = 2.0 * at.x[0]; }
  double value = 0.0;
};
class ReadsShared final : public StageTerm {
 public:
  explicit ReadsShared(Shared<Twice> twice) : twice_(twice) {}
  Index size() const override { return 1; }
  void Evaluate(const StagePoint&, const SharedValues& shared, VectorRef values,
                MatrixRef* jacobian) const override {
    values[0] = twice_(shared).value;
    if (jacobian != nullptr) (*jacobian)(0, 0) = 2.0;
  }

 private:
  Shared<Twice> twice_;
};

// Shared values are those of the stage's point. An error is better than using
// them for another one.
TEST(IntegrateTest, SharedValuesOnlyAtTheStagesPoint) {
  const auto next_state = [](Scheme scheme) {
    StageBuilder stage(Euclidean(1), 0);
    const auto twice = stage.Share(Twice());
    stage.SetDynamics(
        Integrate(std::make_shared<ReadsShared>(twice), 0.5, scheme));
    const std::unique_ptr<Stage> built = stage.Build();
    const Eigen::VectorXd x = Eigen::VectorXd::Constant(1, 3.0), none;
    Eigen::VectorXd next(1);
    built->NewPoint({0, x, none, none});
    built->Dynamics({0, x, none, none}, next, nullptr);
    return next[0];
  };
  EXPECT_EQ(next_state(Scheme::kEuler), 6.0);
  EXPECT_THROW(next_state(Scheme::kRk4), std::logic_error);
}

// Newton's method must not stop early for a small state beside a large one.
TEST(IntegrateTest, RadauSolvesStatesOfDifferentSizes) {
  const auto rate = Autodiff(2, [](auto&& x, auto&&, auto&& dx) {
    dx[0] = 0.0 * x[0];
    dx[1] = -5e3 * x[1] * x[1];
  });
  const auto step = Integrate(rate, 1.0, Scheme::kRadau5, 4);
  const Eigen::VectorXd none;
  const auto end = [&](double large) {
    const Eigen::VectorXd x = Eigen::Vector2d(large, 1e-3);
    Eigen::VectorXd next(2);
    step->Evaluate({0, x, none, none}, SharedValues(), next, nullptr);
    return next[1];
  };
  EXPECT_NEAR(end(0.0), 1e-3 / 6.0, 1e-6);
  EXPECT_NEAR(end(1e6), end(0.0), 1e-9);
}

}  // namespace
}  // namespace slop
