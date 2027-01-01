#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "slop/core/allocation_test_util.h"
#include "slop/problem/integrate.h"
#include "slop/problem/manifold.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/phase.h"
#include "slop/problem/stage_builder.h"

namespace slop {
namespace {

using State = std::shared_ptr<const Manifold>;

// The same manifold, as a user would write it: nothing says where it is curved.
// `minimal` also leaves out the functions that have a default.
class Opaque : public Manifold {
 public:
  explicit Opaque(State m, bool minimal = false)
      : m_(std::move(m)), minimal_(minimal) {}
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
  void DifferenceRateJacobians(const ConstVectorRef& from,
                               const ConstVectorRef& to,
                               const ConstVectorRef& velocity, MatrixRef a,
                               MatrixRef b) const override {
    if (minimal_) {
      Manifold::DifferenceRateJacobians(from, to, velocity, a, b);
    } else {
      m_->DifferenceRateJacobians(from, to, velocity, a, b);
    }
  }
  void IntegrateJacobian(const ConstVectorRef& x, MatrixRef j) const override {
    if (minimal_) {
      Manifold::IntegrateJacobian(x, j);
    } else {
      m_->IntegrateJacobian(x, j);
    }
  }
  std::optional<Index> FlatCoordinate(Index i) const override {
    return m_->FlatCoordinate(i);
  }

 private:
  State m_;
  bool minimal_;
};

// `size` smooth functions of everything, in which nothing cancels.
std::shared_ptr<const StageTerm> Mixed(Index size) {
  return Autodiff(size, [size](auto&& x, auto&& u, auto&& p, auto&& out) {
    using std::sin;
    for (Index i = 0; i < size; ++i) {
      out[i] = 0.3 * u[i % 2] + 0.2 * p[1] * x[i % x.size()];
      for (Index j = 0; j < x.size(); ++j) {
        out[i] += 0.4 * sin(1.0 * (i + 1) * (j + 2)) * sin(x[j] + 0.1 * i);
      }
    }
  });
}

struct Motion {
  State state;
  bool acceleration;
  StepLength length;
  Scheme scheme;
  int steps;
};

// [next state, residuals] in the first column, and their Jacobian. The
// residuals are at every point that a phase can have them.
Eigen::MatrixXd Evaluate(const Motion& s) {
  const Index nx = s.state->tangent_size(), np = s.state->point_size();
  const auto rate = Mixed(s.acceleration ? nx / 2 : nx);

  std::unique_ptr<Stage> stage;
  OcpProblem problem(Eigen::VectorXd::Zero(np));
  if (s.length.is_control()) {
    StageBuilder builder(s.state, 2, 2);
    builder.SetDynamics(
        s.acceleration
            ? IntegrateAcceleration(rate, s.length, s.scheme, s.steps)
            : Integrate(rate, s.length, s.scheme, s.steps));
    stage = builder.Build();
  } else {
    Phase phase(s.state, 2, 2);
    s.acceleration ? phase.SetAcceleration(rate) : phase.SetRate(rate);
    phase.AddResidual("mixed", Mixed(2));
    phase.AddStages(
        {.duration = s.length, .scheme = s.scheme, .steps = s.steps}, &problem);
    stage = problem.stage(0).Clone();
  }
  EXPECT_TRUE(stage->Validate().ok()) << stage->Validate();

  // Every quaternion gets its norm from Integrate.
  Eigen::VectorXd x = Eigen::VectorXd::Zero(np), dx(nx);
  for (Index i = 0; i < np; ++i) x[i] = s.state->FlatCoordinate(i) ? 0.2 : 0.5;
  for (Index i = 0; i < nx; ++i) dx[i] = std::sin(3.0 * i + 1.0);
  s.state->Integrate(x, dx, x);
  const Eigen::Vector2d u(0.7, 0.4), p(0.5, -0.8);
  const StagePoint at{0, x, u, p};
  Index m = 0;
  for (const auto& group : stage->structure().residuals) m += group.size;
  Eigen::VectorXd next(np), residuals(m);
  Eigen::MatrixXd d_next = Eigen::MatrixXd::Zero(nx, nx + 4);
  Eigen::MatrixXd d_residuals = Eigen::MatrixXd::Zero(m, nx + 4);
  MatrixRef next_ref = d_next, residuals_ref = d_residuals;
  stage->NewPoint(at);
  stage->Dynamics(at, next, &next_ref);
  stage->Residuals(at, residuals, &residuals_ref);

  // Without derivatives, and again with them in memory that is there by now.
  Eigen::VectorXd only_values(np);
  stage->NewPoint(at);
  stage->Dynamics(at, only_values, nullptr);
  EXPECT_LT((only_values - next).lpNorm<Eigen::Infinity>(), 1e-13);

  Eigen::MatrixXd all = Eigen::MatrixXd::Zero(np + nx + 2 * m, nx + 4);
  all.col(0).head(np) = next;
  all.col(0).segment(np, m) = residuals;
  all.middleRows(np + m, nx) = d_next;
  all.bottomRows(m) = d_residuals;
  return all;
}

// What a manifold says about its parts saves work and changes no result.
TEST(ManifoldIntervalTest, PartsChangeNoResult) {
  const State q = UnitQuaternion();
  const State nested = Product({q, Product({Euclidean(1), q}), Constant(2)});
  // Half of the steps are velocities.
  const State moving = Product({Euclidean(1), nested, Euclidean(8)});
  const State user = Product(
      {Euclidean(2), std::make_shared<Opaque>(q, true), Euclidean(1), q});
  const State robot = Product({Euclidean(2), q, Euclidean(1), Euclidean(6)});
  const State alone = std::make_shared<Opaque>(robot, true);
  for (const State& state : {moving, user, alone, q}) {
    for (bool acceleration : {false, true}) {
      if (acceleration && state != moving && state != alone) continue;
      for (const StepLength& length :
           {StepLength(0.3), StepLength::Parameter(0, 0.6),
            StepLength::Control(1, 0.75)}) {
        for (Scheme scheme : {Scheme::kEuler, Scheme::kSemiImplicitEuler,
                              Scheme::kHeun, Scheme::kRk4, Scheme::kRadau5}) {
          if (scheme == Scheme::kSemiImplicitEuler && !acceleration) continue;
          for (int steps : {1, 3}) {
            SCOPED_TRACE(absl::StrCat(
                "state of size ", state->tangent_size(), ", acceleration ",
                acceleration, ", variable ", length.is_variable(), ", control ",
                length.is_control(), ", scheme ", static_cast<int>(scheme),
                ", steps ", steps));
            Motion motion{state, acceleration, length, scheme, steps};
            const Eigen::MatrixXd with_parts = Evaluate(motion);
            motion.state = std::make_shared<Opaque>(state);
            const Eigen::MatrixXd without = Evaluate(motion);
            EXPECT_LT((with_parts - without).lpNorm<Eigen::Infinity>(),
                      1e-12 * (1.0 + without.lpNorm<Eigen::Infinity>()));
          }
        }
      }
    }
  }
}

// Stages of equal size take turns with the same scratch space.
TEST(ManifoldIntervalTest, PartsOfDifferentSizesDoNotAllocate) {
  const State q = UnitQuaternion();
  const State pair = std::make_shared<Opaque>(Product({q, Euclidean(3)}));
  const State states[] = {Product({q, pair}), Product({q, Euclidean(6)})};
  const Eigen::VectorXd x = Eigen::VectorXd::Constant(11, 0.5);
  const Eigen::Vector2d u(0.7, 0.4), p(0.5, -0.8);
  for (Scheme scheme :
       {Scheme::kEuler, Scheme::kHeun, Scheme::kRk4, Scheme::kRadau5}) {
    for (bool allowed : {true, false}) {
      for (const State& state : states) {
        const Eigen::VectorXd start = x.head(state->point_size());
        StageBuilder builder(state, 2, 2);
        builder.SetDynamics(
            Integrate(Mixed(state->tangent_size()), 0.3, scheme, 2));
        const auto stage = builder.Build();
        ASSERT_TRUE(stage->Validate().ok()) << stage->Validate();
        Eigen::VectorXd next(start.size());
        Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(9, 13);
        MatrixRef ref = jacobian;
        const StagePoint at{0, start, u, p};
        AllowEigenAllocation(allowed);
        stage->Dynamics(at, next, nullptr);
        stage->Dynamics(at, next, &ref);
        AllowEigenAllocation(true);
      }
    }
  }
}

// dx[i] = (i + 1) u[0], with derivatives by steps and not by coordinates.
class OwnJacobian final : public StageTerm {
 public:
  explicit OwnJacobian(Index size) : size_(size) {}
  Index size() const override { return size_; }
  void Evaluate(const StagePoint& at, const SharedValues&, VectorRef values,
                MatrixRef* jacobian) const override {
    for (Index i = 0; i < size_; ++i) {
      values[i] = (i + 1.0) * at.u[0];
      if (jacobian) (*jacobian)(i, size_) = i + 1.0;
    }
  }

 private:
  Index size_;
};

TEST(ManifoldIntervalTest, RateWithItsOwnJacobian) {
  const State state = Product({Euclidean(1), UnitQuaternion(), Euclidean(2)});
  const Eigen::VectorXd x = Eigen::VectorXd::Constant(7, 0.5), p;
  const Eigen::VectorXd u = Eigen::VectorXd::Constant(1, 0.3);
  const auto evaluate = [&](std::shared_ptr<const StageTerm> rate) {
    StageBuilder builder(state, 1);
    builder.SetDynamics(Integrate(std::move(rate), 0.3, Scheme::kRk4, 2));
    Eigen::VectorXd next(7);
    Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(6, 7);
    MatrixRef ref = jacobian;
    builder.Build()->Dynamics({0, x, u, p}, next, &ref);
    return jacobian;
  };
  const Eigen::MatrixXd a = evaluate(std::make_shared<OwnJacobian>(6));
  const Eigen::MatrixXd b =
      evaluate(Autodiff(6, [](auto&&, auto&& u, auto&& dx) {
        for (Index i = 0; i < 6; ++i) dx[i] = (i + 1.0) * u[0];
      }));
  EXPECT_LT((a - b).lpNorm<Eigen::Infinity>(), 1e-14);
}

struct Part {
  State manifold;
  Index point, step;
};
class WithParts final : public Opaque {
 public:
  WithParts(State m, std::vector<Part> parts)
      : Opaque(std::move(m)), parts_(std::move(parts)) {}
  void ForEachPart(VisitPart visit) const override {
    for (const Part& p : parts_) visit(*p.manifold, p.point, p.step);
  }

 private:
  std::vector<Part> parts_;
};

TEST(ManifoldIntervalTest, PartsHaveEveryCoordinateOnce) {
  const State q = UnitQuaternion(), one = Euclidean(1);
  const auto message = [&](std::vector<Part> parts) {
    StageBuilder builder(
        std::make_shared<WithParts>(Product({q, one}), std::move(parts)), 2, 2);
    builder.SetDynamics(Integrate(Mixed(4), 0.3));
    return std::string(builder.Build()->Validate().message());
  };
  using testing::HasSubstr;
  EXPECT_EQ(message({{one, 4, 3}, {q, 0, 0}}), "");
  EXPECT_THAT(message({{q, 0, 0}}), HasSubstr("point coordinate 4 is in 0"));
  EXPECT_THAT(message({{q, 0, 0}, {one, 4, 2}}),
              HasSubstr("step coordinate 2 is in 2"));
  EXPECT_THAT(message({{q, 0, 0}, {one, 5, 3}}),
              HasSubstr("no point coordinate 5"));
  EXPECT_THAT(message({{q, 0, 0}, {one, 4, -1}}),
              HasSubstr("no step coordinate -1"));
}

}  // namespace
}  // namespace slop
