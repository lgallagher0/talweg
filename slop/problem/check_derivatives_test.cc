#include "slop/problem/check_derivatives.h"

#include <cmath>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "slop/problem/nlp_builder.h"
#include "slop/problem/ocp_test_problems_test_util.h"
#include "slop/problem/test_problems_test_util.h"

namespace slop {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

TEST(CheckDerivativesTest, AcceptsCorrectProblems) {
  Hs071 dense;
  DiskRosenbrock sparse(SparseLayout{.jacobian = {{{0, 1}, {0, 0}}},
                                     .residual_jacobian = {},
                                     .hessian = {{{1, 1}, {0, 0}, {1, 0}}}});
  auto errors = CheckDerivatives(dense, Eigen::Vector4d(1.0, 2.0, 3.0, 5.0));
  ASSERT_TRUE(errors.ok()) << errors.status();
  EXPECT_TRUE(errors->empty()) << ToString(*errors);
  errors = CheckDerivatives(sparse, Eigen::Vector2d(0.3, 0.8));
  ASSERT_TRUE(errors.ok()) << errors.status();
  EXPECT_TRUE(errors->empty()) << ToString(*errors);

  // Without rotations, since RandomStage does not have that exact Hessian.
  OcpProblem ocp = MakeIrregularProblem({.rotations = false});
  Trajectory at = ocp.MakeTrajectory();
  at.x = RandomPoint(ocp, 1);
  errors = CheckDerivatives(ocp, at);
  ASSERT_TRUE(errors.ok()) << errors.status();
  EXPECT_TRUE(errors->empty()) << ToString(*errors);
  auto flat = AsNlp(std::move(ocp));
  errors = CheckDerivatives(*flat, at.x);
  ASSERT_TRUE(errors.ok()) << errors.status();
  EXPECT_TRUE(errors->empty()) << ToString(*errors);
}

// The cost is 2 u + u^2.5 for a control that is fixed at 0.
class Brake final : public Stage {
 public:
  explicit Brake(double slope) : slope_(slope) {
    structure_.state = Euclidean(1);
    structure_.num_controls = 1;
    structure_.u_lower = structure_.u_upper = Eigen::VectorXd::Zero(1);
    structure_.cost_gradient = DerivativeSource::kAnalytic;
  }
  const StageStructure& structure() const override { return structure_; }
  double Cost(const StagePoint& at, VectorRef* gradient) override {
    if (gradient != nullptr) {
      *gradient << 0.0, slope_ + 2.5 * std::pow(at.u[0], 1.5);
    }
    return 2.0 * at.u[0] + std::pow(at.u[0], 2.5);
  }
  std::unique_ptr<Stage> Clone() const override {
    return std::make_unique<Brake>(*this);
  }

 private:
  double slope_;
  StageStructure structure_;
};

enum class Mistake {
  kNone,
  kGradient,
  kForgottenEntry,
  kStaleEntry,
  kPattern,
  kHessian
};

// f = x0^2 x1, c = (x0 x1, x1^3).
class Wrong final : public Nlp {
 public:
  explicit Wrong(Mistake mistake) : mistake_(mistake) {
    structure_.num_variables = 2;
    for (const char* name : {"first", "second"}) {
      structure_.constraints.push_back({.name = name,
                                        .lower = Eigen::VectorXd::Zero(1),
                                        .upper = Eigen::VectorXd::Zero(1),
                                        .soft = {}});
    }
    structure_.hessian = DerivativeSource::kAnalytic;
    SparseLayout layout;
    layout.jacobian.nonzeros = {{0, 0}, {1, 1}};
    if (mistake != Mistake::kPattern)
      layout.jacobian.nonzeros.push_back({0, 1});
    layout.hessian.nonzeros = {{0, 0}, {1, 0}, {1, 1}};
    structure_.layout = layout;
  }
  const NlpStructure& structure() const override { return structure_; }
  double Objective(const ConstVectorRef& x, VectorRef* g) override {
    if (g != nullptr) {
      (*g)[0] = 2 * x[0] * x[1];
      (*g)[1] = mistake_ == Mistake::kGradient ? -x[0] * x[0] : x[0] * x[0];
    }
    return x[0] * x[0] * x[1];
  }
  void Constraints(const ConstVectorRef& x, VectorRef c,
                   MatrixRef* j) override {
    c << x[0] * x[1], x[1] * x[1] * x[1];
    if (j == nullptr) return;
    ++calls_;
    (*j)(0, 0) = x[1];
    const bool stale = mistake_ == Mistake::kStaleEntry && calls_ > 1;
    if (mistake_ != Mistake::kPattern && !stale) (*j)(0, 1) = x[0];
    if (mistake_ != Mistake::kForgottenEntry) (*j)(1, 1) = 3 * x[1] * x[1];
  }
  void LagrangianHessian(const ConstVectorRef& x, double s,
                         const ConstVectorRef& w, MatrixRef h) override {
    h(0, 0) = 2 * s * x[1];
    h(1, 0) = 2 * s * x[0] + w[0];
    h(1, 1) = (mistake_ == Mistake::kHessian ? 5 : 6) * w[1] * x[1];
  }

 private:
  Mistake mistake_;
  int calls_ = 0;
  NlpStructure structure_;
};

TEST(CheckDerivativesTest, NamesWhatIsWrong) {
  const auto check = [](Mistake mistake) {
    Wrong problem(mistake);
    auto errors = CheckDerivatives(problem, Eigen::Vector2d(0.7, 1.3));
    EXPECT_TRUE(errors.ok()) << errors.status();
    // Wrong first derivatives make the Hessian look wrong too.
    if (mistake != Mistake::kNone) {
      EXPECT_FALSE(errors->empty());
      errors->resize(1);
    }
    return ToString(*errors);
  };
  EXPECT_EQ(check(Mistake::kNone), "");
  EXPECT_THAT(check(Mistake::kGradient),
              HasSubstr("objective, d/d x[1]: -0.49, but finite differences "
                        "give 0.49"));
  EXPECT_THAT(check(Mistake::kForgottenEntry),
              HasSubstr("constraint second, row 0, d/d x[1]: 0, but"));
  EXPECT_THAT(check(Mistake::kPattern),
              HasSubstr("constraint first, row 0, d/d x[1]: 0, but"));
  EXPECT_THAT(check(Mistake::kStaleEntry), HasSubstr("constraint first"));
  EXPECT_THAT(check(Mistake::kHessian),
              HasSubstr("constraint second Hessian, row 1, d/d x[1]"));
}

// x[0] and u[0] are fixed at the edge of the domain of these functions.
TEST(CheckDerivativesTest, ChecksFixedVariables) {
  for (const double slope : {2.0, 3.0}) {
    NlpBuilder builder(1);
    builder.SetBounds(Equal(0.0));
    builder.SetObjective(
        [](const ConstVectorRef& x) {
          return 2.0 * x[0] + std::pow(x[0], 2.5);
        },
        [slope](const ConstVectorRef& x, VectorRef gradient) {
          gradient[0] = slope + 2.5 * std::pow(x[0], 1.5);
        });
    auto errors = CheckDerivatives(*builder.Build(), Eigen::VectorXd::Zero(1));
    ASSERT_TRUE(errors.ok()) << errors.status();
    EXPECT_EQ(errors->size(), slope == 2.0 ? 0 : 1) << ToString(*errors);

    OcpProblem ocp(Eigen::VectorXd::Zero(1));
    ocp.AddStage(std::make_unique<Brake>(slope));
    errors = CheckDerivatives(ocp, ocp.MakeTrajectory());
    ASSERT_TRUE(errors.ok()) << errors.status();
    EXPECT_EQ(errors->size(), slope == 2.0 ? 0 : 1) << ToString(*errors);
  }
}

// Errors of one objective with a gradient at x.
size_t CountErrors(const std::function<double(double)>& f,
                   const std::function<double(double)>& gradient, double x,
                   const Bounds& bounds) {
  NlpBuilder builder(1);
  builder.SetBounds(bounds);
  builder.SetObjective([f](const ConstVectorRef& x) { return f(x[0]); },
                       [gradient](const ConstVectorRef& x, VectorRef g) {
                         g[0] = gradient(x[0]);
                       });
  const auto errors =
      CheckDerivatives(*builder.Build(), Eigen::VectorXd::Constant(1, x));
  EXPECT_TRUE(errors.ok()) << errors.status();
  return errors.ok() ? errors->size() : 0;
}

TEST(CheckDerivativesTest, BoundsDoNotMatterInside) {
  const auto square = [](double x) { return x * x; };
  const auto slope = [](double x) { return 2.0 * x; };
  const auto infinite = [](double) { return kInfinity; };
  const auto size = [](double x) { return std::abs(x); };
  const auto sign = [](double x) { return x < 0.0 ? -1.0 : 1.0; };
  // Free, fixed, and without room for a probe.
  for (const Bounds& bounds :
       {Bounds{}, Equal(1.0),
        Bounds{.lower = 1.0, .upper = std::nextafter(1.0, 2.0)}}) {
    EXPECT_EQ(CountErrors(square, slope, 1.0, bounds), 0);
    EXPECT_EQ(CountErrors(square, infinite, 1.0, bounds), 1);
  }
  // No derivative is right at a kink.
  EXPECT_EQ(CountErrors(size, sign, 0.0, {}), 1);
  EXPECT_EQ(CountErrors(size, sign, 0.0, Equal(0.0)), 1);
}

TEST(CheckDerivativesTest, AnUndefinedHessianIsWrong) {
  NlpBuilder builder(2);
  builder.SetObjective(
      [](const ConstVectorRef& x) { return x.squaredNorm(); },
      [](const ConstVectorRef& x, VectorRef gradient) { gradient = 2.0 * x; });
  builder.SetHessian([](const ConstVectorRef&, double scale,
                        const ConstVectorRef&, MatrixRef hessian) {
    hessian.dense().setIdentity();
    hessian.dense() *= 2.0 * scale;
    hessian(1, 1) = std::nan("");
  });
  const auto errors =
      CheckDerivatives(*builder.Build(), Eigen::Vector2d(1.0, 2.0));
  ASSERT_TRUE(errors.ok()) << errors.status();
  EXPECT_THAT(ToString(*errors),
              HasSubstr("objective Hessian, row 1, d/d x[1]: nan, but"));
}

TEST(CheckDerivativesTest, NamesTheStage) {
  OcpProblem problem = MakeIrregularProblem({.rotations = false});
  // Claims that its dynamics do not depend on the last control.
  class Broken final : public Stage {
   public:
    explicit Broken(const Stage& stage) : stage_(stage.Clone()) {}
    const StageStructure& structure() const override {
      return stage_->structure();
    }
    void NewPoint(const StagePoint& at) override { stage_->NewPoint(at); }
    double Cost(const StagePoint& at, VectorRef* g) override {
      return stage_->Cost(at, g);
    }
    void Residuals(const StagePoint& at, VectorRef v, MatrixRef* j) override {
      stage_->Residuals(at, v, j);
    }
    void Constraints(const StagePoint& at, VectorRef v, MatrixRef* j) override {
      stage_->Constraints(at, v, j);
    }
    void Dynamics(const StagePoint& at, VectorRef v, MatrixRef* j) override {
      stage_->Dynamics(at, v, j);
      if (j != nullptr) (*j)(1, at.x.size() + 2) = 0.0;
    }
    std::unique_ptr<Stage> Clone() const override {
      return std::make_unique<Broken>(*stage_);
    }

   private:
    std::unique_ptr<Stage> stage_;
  };
  OcpProblem broken(problem.initial_state());
  for (Index k = 0; k < 4; ++k) {
    broken.AddStage(k == 2 ? std::make_unique<Broken>(problem.stage(k))
                           : problem.stage(k).Clone());
  }
  Trajectory at = broken.MakeTrajectory();
  at.x = RandomPoint(broken, 1);
  const auto errors = CheckDerivatives(broken, at);
  ASSERT_TRUE(errors.ok()) << errors.status();
  ASSERT_FALSE(errors->empty());
  EXPECT_THAT(ToString(errors->front()),
              HasSubstr("stage 2, dynamics, row 1, d/d u[2]: 0, but"));
}

TEST(DetectSparsityTest, FindsThePattern) {
  // Dense, but with a sparse structure to find.
  class Plain final : public Nlp {
   public:
    explicit Plain(bool analytic) : inner_(Mistake::kNone) {
      structure_ = inner_.structure();
      structure_.layout = DenseLayout{};
      structure_.x_lower = Eigen::Vector2d(0.0, 0.0);
      if (!analytic) {
        structure_.jacobian = DerivativeSource::kFiniteDifference;
        structure_.hessian.reset();
      }
    }
    const NlpStructure& structure() const override { return structure_; }
    double Objective(const ConstVectorRef& x, VectorRef* g) override {
      return inner_.Objective(x, g);
    }
    void Constraints(const ConstVectorRef& x, VectorRef c,
                     MatrixRef* j) override {
      inner_.Constraints(x, c, j);
    }
    void LagrangianHessian(const ConstVectorRef& x, double s,
                           const ConstVectorRef& w, MatrixRef h) override {
      inner_.LagrangianHessian(x, s, w, h);
    }

   private:
    Wrong inner_;
    NlpStructure structure_;
  };
  for (bool analytic : {true, false}) {
    Plain problem(analytic);
    // Every derivative but one is zero here, so probes have to move away.
    const auto layout = DetectSparsity(problem, Eigen::Vector2d(0.0, 0.0));
    ASSERT_TRUE(layout.ok()) << layout.status();
    EXPECT_THAT(layout->jacobian.nonzeros,
                UnorderedElementsAre(Pair(0, 0), Pair(0, 1), Pair(1, 1)));
    EXPECT_THAT(layout->hessian.nonzeros,
                ElementsAre(Pair(0, 0), Pair(1, 0), Pair(1, 1)));
  }
  Wrong sparse(Mistake::kNone);
  EXPECT_FALSE(DetectSparsity(sparse, Eigen::Vector2d(0.0, 0.0)).ok());
}

}  // namespace
}  // namespace slop
