#include "slop/problem/finite_difference.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "slop/core/allocation_test_util.h"
#include "slop/core/random_test_util.h"
#include "slop/core/stored_matrix.h"
#include "slop/problem/evaluator.h"
#include "slop/problem/nlp_builder.h"
#include "slop/problem/nlp_view.h"
#include "slop/problem/ocp_test_problems_test_util.h"
#include "slop/problem/stage_builder.h"
#include "slop/problem/test_problems_test_util.h"

namespace slop {
namespace {

using ::testing::HasSubstr;
constexpr DerivativeSource kDifference = DerivativeSource::kFiniteDifference;

std::unique_ptr<Evaluator> Make(std::unique_ptr<Nlp> problem,
                                const EvaluatorOptions& options = {}) {
  auto evaluator = MakeEvaluator(std::move(problem), options);
  EXPECT_TRUE(evaluator.ok()) << evaluator.status();
  (*evaluator)->StartSolve();
  return *std::move(evaluator);
}

NlpStructure WithDifferences(NlpStructure s) {
  s.gradient = s.jacobian = s.residual_jacobian = kDifference;
  s.hessian = kDifference;
  return s;
}

// A symmetric matrix must come back from its products with the groups.
void CheckSymmetric(Index n, const SparsityPattern& pattern, size_t max_groups,
                    bool average) {
  const StoredMatrix empty = StoredMatrix::Sparse(n, n, pattern, true);
  StoredMatrix matrix = empty;
  const SparseIndex& index = matrix.index();
  double next = 1.0;
  for (Index p = 0; p < index.num_entries(); ++p) {
    matrix.values()[index.position[p]] = next += 0.37;
  }
  const Eigen::MatrixXd dense = matrix.ToDense();
  const SymmetricProbes probes = ColorSymmetric(index, average);
  EXPECT_LE(probes.groups.size(), max_groups);
  StoredMatrix result = empty;
  for (size_t g = 0; g < probes.groups.size(); ++g) {
    Eigen::VectorXd product = Eigen::VectorXd::Zero(n);
    for (Index j : probes.groups[g]) product += dense.col(j);
    for (const SymmetricProbes::Entry& e : probes.entries[g]) {
      result.values()[e.position] += e.weight * product[e.row];
    }
  }
  EXPECT_LT((result.ToDense() - dense).norm(), 1e-9);
}

TEST(ColoringTest, SymmetricPatterns) {
  SparsityPattern arrow, chain, repeated{{{0, 0}, {2, 0}, {2, 0}, {3, 3}}};
  for (Index i = 0; i < 50; ++i) {
    arrow.nonzeros.emplace_back(i, i);
    arrow.nonzeros.emplace_back(49, i);
    chain.nonzeros.emplace_back(i, i);
    if (i > 0) chain.nonzeros.emplace_back(i, i - 1);
  }
  CheckSymmetric(50, arrow, 2, false);
  CheckSymmetric(50, arrow, 50, true);
  CheckSymmetric(50, chain, 4, false);
  CheckSymmetric(50, chain, 3, true);
  CheckSymmetric(5, repeated, 2, false);
  std::mt19937 random = SeededRandom(1);
  for (int trial = 0; trial < 50; ++trial) {
    SparsityPattern pattern;
    for (Index j = 0; j < 20; ++j) {
      for (Index i = j; i < 20; ++i) {
        if (random() % 5 == 0) pattern.nonzeros.emplace_back(i, j);
      }
    }
    CheckSymmetric(20, pattern, 20, false);
    CheckSymmetric(20, pattern, 20, true);
  }
}

// c_i = x_i^2 x_{i+1} + sin(x_{i+2}), f = sum x_i^2 x_{i+1}.
class Chain final : public Nlp {
 public:
  explicit Chain(Index n) : n_(n) {
    structure_.num_variables = n;
    structure_.constraints.push_back({.name = "chain",
                                      .lower = Eigen::VectorXd::Zero(n - 2),
                                      .upper = Eigen::VectorXd::Zero(n - 2),
                                      .soft = {}});
    SparseLayout layout;
    for (Index i = 0; i < n - 2; ++i) {
      for (Index j = 0; j < 3; ++j) {
        layout.jacobian.nonzeros.emplace_back(i, i + 2 - j);
      }
    }
    // Listed twice. The sum must still be right.
    layout.jacobian.nonzeros.emplace_back(0, 0);
    for (Index i = 0; i < n; ++i) {
      layout.hessian.nonzeros.emplace_back(i, i);
      if (i > 0) layout.hessian.nonzeros.emplace_back(i, i - 1);
    }
    structure_.layout = layout;
  }
  const NlpStructure& structure() const override { return structure_; }
  NlpStructure& mutable_structure() { return structure_; }

  double Objective(const ConstVectorRef& x, VectorRef* gradient) override {
    double f = 0.0;
    for (Index i = 0; i + 1 < n_; ++i) {
      f += x[i] * x[i] * x[i + 1];
      if (gradient != nullptr) {
        (*gradient)[i] += 2 * x[i] * x[i + 1];
        (*gradient)[i + 1] += x[i] * x[i];
      }
    }
    return f;
  }
  void Constraints(const ConstVectorRef& x, VectorRef c,
                   MatrixRef* jacobian) override {
    for (Index i = 0; i < n_ - 2; ++i) {
      c[i] = x[i] * x[i] * x[i + 1] + std::sin(x[i + 2]);
      if (jacobian == nullptr) continue;
      (*jacobian)(i, i) = 2 * x[i] * x[i + 1];
      (*jacobian)(i, i + 1) = x[i] * x[i];
      (*jacobian)(i, i + 2) = std::cos(x[i + 2]);
    }
  }
  void LagrangianHessian(const ConstVectorRef& x, double s,
                         const ConstVectorRef& w, MatrixRef h) override {
    for (Index i = 0; i + 1 < n_; ++i) {
      const double weight = s + (i < n_ - 2 ? w[i] : 0.0);
      h(i, i) += weight * 2 * x[i + 1];
      h(i + 1, i) += weight * 2 * x[i];
      if (i < n_ - 2) h(i + 2, i + 2) -= w[i] * std::sin(x[i + 2]);
    }
  }

 private:
  Index n_;
  NlpStructure structure_;
};

TEST(NlpDifferencesTest, SparseProblemsNeedFewProbes) {
  constexpr Index kSize = 1000;
  auto exact_problem = std::make_unique<Chain>(kSize);
  exact_problem->mutable_structure().hessian = DerivativeSource::kAnalytic;
  auto exact = Make(std::move(exact_problem));
  const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(kSize, -2.0, 1.0);
  const Eigen::VectorXd w = Eigen::VectorXd::LinSpaced(kSize - 2, 0.0, 2.0);
  ASSERT_TRUE(exact->EvaluateDerivatives(x));
  ASSERT_TRUE(exact->EvaluateHessian({}, w));
  for (auto scheme :
       {FiniteDifferenceScheme::kCentral, FiniteDifferenceScheme::kForward}) {
    const bool central = scheme == FiniteDifferenceScheme::kCentral;
    auto problem = std::make_unique<Chain>(kSize);
    problem->mutable_structure().jacobian = kDifference;
    problem->mutable_structure().hessian = kDifference;
    auto evaluator = Make(std::move(problem), {.differences = scheme});
    evaluator->SetScaling(2.0, Eigen::VectorXd::Constant(1, 3.0));
    ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
    EXPECT_EQ(evaluator->counts().finite_difference_probes, central ? 6 : 3);
    EXPECT_EQ(evaluator->counts().gradient, 1);
    EXPECT_EQ(evaluator->counts().jacobian, 0);
    EXPECT_LT((evaluator->derivatives().jacobian.ToDense() -
               3.0 * exact->derivatives().jacobian.ToDense())
                  .lpNorm<Eigen::Infinity>(),
              central ? 1e-8 : 1e-6);
    ASSERT_TRUE(evaluator->EvaluateHessian({.objective = 0.5}, w / 3.0));
    EXPECT_LT(
        (evaluator->hessian().ToDense() - exact->hessian().ToDense()).norm(),
        1e-2);
    EXPECT_LE(evaluator->counts().finite_difference_probes, 100);
    EXPECT_EQ(evaluator->counts().hessian, 0);
  }
}

TEST(NlpDifferencesTest, DenseWithMixedSources) {
  auto exact = Make(std::make_unique<Hs071>());
  const Eigen::Vector4d x(1.0, 4.7, 5.0, 1.4);  // On two bounds.
  const Eigen::Vector2d w(-0.7, 0.4);
  ASSERT_TRUE(exact->EvaluateDerivatives(x));
  for (int mask = 0; mask < 32; ++mask) {
    auto problem = std::make_unique<Hs071>();
    NlpStructure& s = problem->mutable_structure();
    if (mask & 1) s.gradient = kDifference;
    if (mask & 2) s.constraints[0].jacobian = kDifference;
    if (mask & 4) s.constraints[1].jacobian = kDifference;
    if (mask & 8) s.objective_hessian = kDifference;
    if (mask & 16) s.constraints[1].hessian = kDifference;
    auto evaluator = Make(std::move(problem));
    ASSERT_TRUE(evaluator->EvaluateDerivatives(x));
    EXPECT_LT(
        (evaluator->derivatives().gradient - exact->derivatives().gradient)
            .norm(),
        3e-6);
    EXPECT_LT((evaluator->derivatives().jacobian.ToDense() -
               exact->derivatives().jacobian.ToDense())
                  .norm(),
              3e-6);
    for (double objective : {0.0, 1.5}) {
      ASSERT_TRUE(exact->EvaluateHessian({.objective = objective}, w));
      ASSERT_TRUE(evaluator->EvaluateHessian({.objective = objective}, w));
      EXPECT_LT(
          (evaluator->hessian().ToDense() - exact->hessian().ToDense()).norm(),
          2e-2)
          << mask;
    }
  }
}

// Differences of the whole vector, with the pattern and manifold of a control
// problem, against those of each stage.
TEST(NlpDifferencesTest, ManifoldsInAnOcpLayout) {
  OcpProblem problem = MakeIrregularProblem();
  const Eigen::VectorXd x = RandomPoint(problem, 4);
  for (Index k = 0; k < problem.num_stages(); ++k) {
    // The dynamics' own Hessian leaves out the curvature of the next state.
    static_cast<RandomStage&>(problem.stage(k))
        .mutable_structure()
        .dynamics_hessian = kDifference;
  }
  auto flat = AsNlp(problem.Clone());
  auto exact = Make(flat->Clone());
  auto rough = Make(std::make_unique<NlpView>(
      flat.get(), WithDifferences(flat->structure())));
  ASSERT_TRUE(exact->EvaluateDerivatives(x));
  ASSERT_TRUE(rough->EvaluateDerivatives(x));
  EXPECT_LT(
      (exact->derivatives().gradient - rough->derivatives().gradient).norm(),
      1e-8);
  EXPECT_LT((exact->derivatives().jacobian.ToDense() -
             rough->derivatives().jacobian.ToDense())
                .norm(),
            1e-8);
  Eigen::VectorXd w = Eigen::VectorXd::LinSpaced(exact->info().num_rows, 1, 2);
  const HessianParts parts = {.dynamics = false};
  ASSERT_TRUE(exact->EvaluateHessian(parts, w));
  ASSERT_TRUE(rough->EvaluateHessian(parts, w));
  EXPECT_LT((exact->hessian().ToDense() - rough->hessian().ToDense()).norm(),
            2e-3);
}

TEST(NlpDifferencesTest, DoesNotAllocateOnceSetUp) {
  Hs071 problem;
  auto evaluator = Make(std::make_unique<NlpView>(
      &problem, WithDifferences(problem.structure())));
  const Eigen::VectorXd x = Eigen::Vector4d(1.0, 4.0, 5.0, 2.0);
  const Eigen::VectorXd w = Eigen::Vector2d(1.0, 1.0);
  AllowEigenAllocation(false);
  const bool ok =
      evaluator->EvaluateDerivatives(x) && evaluator->EvaluateHessian({}, w);
  AllowEigenAllocation(true);
  EXPECT_TRUE(ok);
}

TEST(ProbeSpaceTest, ProbesNeverCrossABound) {
  std::mt19937 random = SeededRandom(3);
  UniformReal uniform(0.0, 1.0);
  ProbeSpace space(nullptr, 1);
  ProbeSteps steps{Eigen::VectorXd::Zero(1), Eigen::VectorXd::Zero(1)};
  Eigen::VectorXd z(1);
  for (int i = 0; i < 100000; ++i) {
    space.upper[0] = uniform(random);
    space.lower[0] = -uniform(random);
    // At a bound up to rounding, on either side, or close to it.
    const double start = 10.0 * (uniform(random) - 0.5);
    const double bound = i % 2 == 0 ? space.upper[0] : space.lower[0];
    z[0] = start + (bound - start);
    if (i % 3 == 0) z[0] += 1e-8 * (uniform(random) - 0.5);
    const double central = i % 5 == 0 ? 0.0 : kCentralStep;
    space.ChooseSteps(z, central, kOneSidedStep, &steps);
    ASSERT_LE(z[0] + steps.plus[0], std::max(z[0], space.upper[0]));
    ASSERT_GE(z[0] - steps.minus[0], std::min(z[0], space.lower[0]));
    ASSERT_GT(steps.plus[0] + steps.minus[0], 1e-9);
  }
}

// f = x^4, with the residual r = x.
class Quartic final : public Nlp {
 public:
  Quartic() {
    structure_.num_variables = 1;
    structure_.residuals.push_back({.name = "r", .size = 1});
    structure_.hessian = DerivativeSource::kFiniteDifference;
  }
  NlpStructure& mutable_structure() { return structure_; }
  const NlpStructure& structure() const override { return structure_; }
  double Objective(const ConstVectorRef& x, VectorRef* g) override {
    largest = std::max(largest, x[0]);
    if (g != nullptr) (*g)[0] = 4.0 * std::pow(x[0], 3);
    return std::pow(x[0], 4);
  }
  void Residuals(const ConstVectorRef& x, VectorRef r, MatrixRef* j) override {
    r[0] = x[0];
    if (j != nullptr) (*j)(0, 0) = 1.0;
  }

  double largest = -kInfinity;

 private:
  NlpStructure structure_;
};

TEST(NlpDifferencesTest, ProbesGoInwardsFromJustOutside) {
  auto problem = std::make_unique<Quartic>();
  Quartic& user = *problem;
  user.mutable_structure().x_lower = Eigen::VectorXd::Zero(1);
  user.mutable_structure().x_upper = Eigen::VectorXd::Constant(1, 0.7);
  user.mutable_structure().gradient = DerivativeSource::kFiniteDifference;
  auto evaluator = MakeEvaluator(std::move(problem), {});
  ASSERT_TRUE(evaluator.ok()) << evaluator.status();
  (*evaluator)->StartSolve();
  const double x = std::nextafter(0.7, 1.0);
  ASSERT_TRUE(
      (*evaluator)->EvaluateDerivatives(Eigen::VectorXd::Constant(1, x)));
  EXPECT_NEAR((*evaluator)->derivatives().gradient[0], 4 * x * x * x + x, 1e-6);
  ASSERT_TRUE((*evaluator)->EvaluateHessian({}, Eigen::VectorXd(0)));
  EXPECT_EQ(user.largest, x);
}

// The domain of this function is much smaller than a usual probe.
TEST(NlpDifferencesTest, ProbesHaveTheSizeOfAVariable) {
  const auto f = [](double x) { return 1e6 * x - std::log(1e6 * x); };
  NlpBuilder builder(1);
  builder.SetObjective([f](const ConstVectorRef& x) { return f(x[0]); },
                       FiniteDifference{});
  StageBuilder stage(Euclidean(1), 0);
  stage.AddCost(
      "cost", [f](const StagePoint& at, VectorRef out) { out[0] = f(at.x[0]); },
      FiniteDifference{});
  const Eigen::VectorXd x = Eigen::VectorXd::Constant(1, 2e-6);
  OcpProblem ocp(x);
  ocp.AddStage(stage.Build());
  absl::StatusOr<std::unique_ptr<Evaluator>> evaluators[] = {
      MakeEvaluator(builder.Build(), {}), MakeEvaluator(std::move(ocp), {})};
  for (auto& evaluator : evaluators) {
    ASSERT_TRUE(evaluator.ok()) << evaluator.status();
    (*evaluator)->SetStepSizes(Eigen::VectorXd::Constant(1, 1e-6));
    (*evaluator)->StartSolve();
    ASSERT_TRUE((*evaluator)->EvaluateDerivatives(x));
    EXPECT_NEAR((*evaluator)->derivatives().gradient[0], 5e5, 1.0);
  }
}

// Each is used at the edge of its domain, except for the last one.
Eigen::VectorXd Roots(const ConstVectorRef& x) {
  return Eigen::Vector4d(std::sqrt(x[0]), std::pow(x[1], 1.5),
                         std::sqrt(1.0 - x[2]), x[3] * x[3]);
}

// One group of probes moves all variables.
class SparseRoots final : public Nlp {
 public:
  SparseRoots(const Eigen::VectorXd& lower, const Eigen::VectorXd& upper) {
    structure_.num_variables = 4;
    structure_.x_lower = lower;
    structure_.x_upper = upper;
    structure_.constraints = {{.name = "roots",
                               .lower = Eigen::Vector4d::Zero(),
                               .upper = Eigen::Vector4d::Constant(9.0),
                               .soft = {}}};
    const SparsityPattern diagonal{{{0, 0}, {1, 1}, {2, 2}, {3, 3}}};
    structure_.layout = SparseLayout{
        .jacobian = diagonal, .residual_jacobian = {}, .hessian = diagonal};
    structure_ = WithDifferences(structure_);
  }
  const NlpStructure& structure() const override { return structure_; }
  double Objective(const ConstVectorRef&, VectorRef*) override { return 0.0; }
  void Constraints(const ConstVectorRef& x, VectorRef c, MatrixRef*) override {
    c = Roots(x);
  }

 private:
  NlpStructure structure_;
};

TEST(NlpDifferencesTest, OneSideOfAnEdgeIsEnough) {
  const Eigen::Vector4d x(0.0, 0.0, 1.0, 1.0);
  const Eigen::Vector4d inwards(1.0, 1.0, -1.0, 0.0);
  for (const bool fixed : {false, true}) {
    const double room = fixed ? 0.0 : kInfinity;
    const Eigen::VectorXd lower = x.array() - room;
    const Eigen::VectorXd upper = x.array() + room;
    StageBuilder stage(Euclidean(0), 4);
    stage.SetControlBounds({.lower = lower, .upper = upper});
    stage.AddConstraint(
        "roots", 4,
        [](const StagePoint& at, VectorRef out) { out = Roots(at.u); },
        FiniteDifference{}, {.lower = 0.0, .upper = 9.0});
    OcpProblem ocp(Eigen::VectorXd(0));
    ocp.AddStage(stage.Build());
    absl::StatusOr<std::unique_ptr<Evaluator>> evaluators[] = {
        MakeEvaluator(std::make_unique<SparseRoots>(lower, upper), {}),
        MakeEvaluator(std::move(ocp), {})};
    for (auto& evaluator : evaluators) {
      ASSERT_TRUE(evaluator.ok()) << evaluator.status();
      (*evaluator)->StartSolve();
      ASSERT_TRUE((*evaluator)->EvaluateDerivatives(x));
      const Eigen::MatrixXd jacobian =
          (*evaluator)->derivatives().jacobian.ToDense();
      EXPECT_GT(jacobian(0, 0), 1e3);  // Infinite in the limit.
      EXPECT_NEAR(jacobian(1, 1), 0.0, 1e-3);
      EXPECT_LT(jacobian(2, 2), -1e3);
      EXPECT_NEAR(jacobian(3, 3), 2.0, 1e-8);
      ASSERT_TRUE(
          (*evaluator)->EvaluateHessian({}, Eigen::Vector4d(0, 1, 1, 1)));
      const Eigen::MatrixXd hessian = (*evaluator)->hessian().ToDense();
      EXPECT_GT(hessian(1, 1), 1.0);
      EXPECT_LT(hessian(2, 2), -1.0);
      EXPECT_NEAR(hessian(3, 3), 2.0, 1e-3);
      // It knows by now where the edges are.
      const int before = (*evaluator)->counts().finite_difference_probes;
      ASSERT_TRUE((*evaluator)->EvaluateDerivatives(x + 1e-9 * inwards));
      EXPECT_LE((*evaluator)->counts().finite_difference_probes - before, 7);
    }
  }
}

TEST(NlpDifferencesTest, NamesWhatIsUndefinedOnBothSides) {
  NlpBuilder builder(2);
  builder.SetObjective([](const ConstVectorRef& x) { return x[0]; },
                       FiniteDifference{});
  builder.AddConstraint("point", 1,
                        [](const ConstVectorRef& x, VectorRef c) {
                          c[0] = x[0] + std::sqrt(-x[1] * x[1]);
                        },
                        FiniteDifference{}, {.lower = 0.0});
  const auto evaluator = Make(builder.Build());
  const Eigen::Vector2d x(1.0, 0.0);
  EXPECT_FALSE(evaluator->EvaluateDerivatives(x));
  EXPECT_THAT(
      evaluator->FindUndefined(x, false),
      AllOf(HasSubstr("point"), HasSubstr("x[1]"), HasSubstr("Autodiff")));
}

TEST(NlpDifferencesTest, DoesNotBlameDifferencesForOtherDerivatives) {
  NlpBuilder builder(1);
  builder.SetObjective([](const ConstVectorRef& x) { return x[0]; },
                       FiniteDifference{});
  builder.AddConstraint(
      "root", 1,
      [](const ConstVectorRef& x, VectorRef c) { c[0] = std::sqrt(x[0]); },
      [](const ConstVectorRef& x, MatrixRef jacobian) {
        jacobian(0, 0) = 0.5 / std::sqrt(x[0]);
      },
      {.upper = 1.0});
  const auto evaluator = Make(builder.Build());
  EXPECT_THAT(
      evaluator->FindUndefined(Eigen::VectorXd::Zero(1), false),
      AllOf(HasSubstr("root"), ::testing::Not(HasSubstr("differences"))));
}

TEST(NlpDifferencesTest, HessiansOfAnalyticGradientsUseSmallSteps) {
  auto problem = std::make_unique<Quartic>();
  problem->mutable_structure().residual_jacobian =
      DerivativeSource::kFiniteDifference;
  auto evaluator = MakeEvaluator(std::move(problem), {});
  ASSERT_TRUE(evaluator.ok()) << evaluator.status();
  (*evaluator)->StartSolve();
  ASSERT_TRUE((*evaluator)->EvaluateDerivatives(Eigen::VectorXd::Ones(1)));
  ASSERT_TRUE((*evaluator)->EvaluateHessian({}, Eigen::VectorXd(0)));
  EXPECT_NEAR((*evaluator)->hessian().dense()(0, 0), 13.0, 1e-5);
}

TEST(NlpDifferencesTest, ExplainsBadPatterns) {
  Chain chain(5);
  NlpStructure s = chain.structure();
  std::get<SparseLayout>(s.layout).jacobian.nonzeros.emplace_back(3, 0);
  auto evaluator = MakeEvaluator(std::make_unique<NlpView>(&chain, s), {});
  EXPECT_THAT(evaluator.status().message(), HasSubstr("(3, 0)"));
  s = chain.structure();
  std::get<SparseLayout>(s.layout).hessian.nonzeros.emplace_back(0, 1);
  evaluator = MakeEvaluator(std::make_unique<NlpView>(&chain, s), {});
  EXPECT_THAT(evaluator.status().message(), HasSubstr("lower triangle"));
}

}  // namespace
}  // namespace slop
