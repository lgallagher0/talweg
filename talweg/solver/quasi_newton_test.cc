#include "talweg/solver/quasi_newton.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <utility>
#include <variant>
#include <vector>

#include "Eigen/Eigenvalues"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "talweg/algorithms/function_nlp_test_util.h"
#include "talweg/core/random_test_util.h"
#include "talweg/problem/autodiff.h"
#include "talweg/problem/nlp_builder.h"
#include "talweg/problem/stage_builder.h"
#include "talweg/problem/test_problems_test_util.h"
#include "talweg/solver/newton.h"
#include "talweg/solver/presets.h"
#include "talweg/solver/solver.h"

namespace talweg {
namespace {

using ::testing::Each;
using ::testing::Lt;
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

Matrix Full(const Matrix& lower) {
  return lower.selfadjointView<Eigen::Lower>();
}

double SmallestEigenvalue(const Matrix& lower) {
  return lower.selfadjointView<Eigen::Lower>().eigenvalues()[0];
}

Matrix Full(const LimitedMemory& memory) {
  const LowRankUpdate& r = memory.low_rank();
  Matrix b = r.u * r.sigma.asDiagonal() * r.u.transpose();
  b.diagonal().array() += memory.identity();
  return b;
}

double SecantError(const Matrix& b, const Vector& s, const Vector& y) {
  return (b * s - y).norm() / y.norm();
}

// A symmetric matrix with eigenvalues between `low` and `high`.
Matrix RandomHessian(Index n, double low, double high, std::mt19937& rng) {
  Normal normal;
  const Matrix a = Matrix::NullaryExpr(n, n, [&] { return normal(rng); });
  const Matrix q = Eigen::HouseholderQR<Matrix>(a).householderQ();
  return q * Vector::LinSpaced(n, low, high).asDiagonal() * q.transpose();
}

Vector RandomVector(Index n, std::mt19937& rng) {
  Normal normal;
  return Vector::NullaryExpr(n, [&] { return normal(rng); });
}

TEST(UpdateSecantTest, MeetsTheSecantEquationUnlessDamped) {
  std::mt19937 rng = SeededRandom(1);
  int counts[2][3] = {};
  int kept_a_fifth = 0;
  for (const SecantUpdate update : {SecantUpdate::kBfgs, SecantUpdate::kSr1}) {
    for (const double low : {0.5, -1.0}) {
      const Matrix h = RandomHessian(6, low, 3.0, rng);
      Matrix b = Matrix::Identity(6, 6);
      for (int k = 0; k < 200; ++k) {
        const Matrix before = b;
        const Vector s = 1e-3 * RandomVector(6, rng);
        const Vector y = h * s;
        const SecantResult result = UpdateSecant(update, s, y, b);
        ++counts[update == SecantUpdate::kSr1][static_cast<int>(result)];
        if (result == SecantResult::kUpdated) {
          EXPECT_LT(SecantError(Full(b), s, y), 1e-8);
        } else if (result == SecantResult::kDamped) {
          // Less often, it starts again.
          const double share = s.dot(Full(b) * s) / s.dot(Full(before) * s);
          kept_a_fifth += std::abs(share - 0.2) < 1e-8;
        } else {
          EXPECT_EQ(b, before);
        }
        if (update == SecantUpdate::kBfgs) {
          EXPECT_GT(SmallestEigenvalue(b), 0.0);
        }
      }
      // SR1 learns a quadratic's Hessian in n steps, even an indefinite one.
      if (update == SecantUpdate::kSr1) {
        EXPECT_LT((Full(b) - h).norm(), 1e-6);
      }
    }
  }
  EXPECT_GT(counts[0][0], 50);
  EXPECT_GT(counts[0][1], 10);
  EXPECT_GT(kept_a_fifth, 0.8 * counts[0][1]);
  EXPECT_EQ(counts[1][1], 0);
}

// The same updates with each variable in its own unit.
TEST(UpdateSecantTest, BfgsDoesNotDependOnUnits) {
  std::mt19937 rng = SeededRandom(11);
  UniformInt<int> exponent(-5, 5);
  for (const double low : {0.5, -1.0}) {
    const Matrix h = RandomHessian(6, low, 3.0, rng);
    Matrix b = Matrix::Identity(6, 6);
    const Vector units =
        Vector::NullaryExpr(6, [&] { return std::pow(10.0, exponent(rng)); });
    Matrix scaled = units.cwiseAbs2().asDiagonal();
    for (int k = 0; k < 20; ++k) {
      const Vector s = RandomVector(6, rng);
      const Vector y = h * s;
      const SecantResult want = UpdateSecant(SecantUpdate::kBfgs, s, y, b);
      const SecantResult got =
          UpdateSecant(SecantUpdate::kBfgs, s.cwiseQuotient(units),
                       y.cwiseProduct(units), scaled);
      ASSERT_EQ(got, want) << k;
      const Matrix back = units.cwiseInverse().asDiagonal() * Full(scaled) *
                          units.cwiseInverse().asDiagonal();
      ASSERT_LT((back - Full(b)).norm(), 1e-6 * b.norm()) << k;
    }
  }
}

TEST(UpdateSecantTest, IgnoresUselessSteps) {
  for (const SecantUpdate update : {SecantUpdate::kBfgs, SecantUpdate::kSr1}) {
    Matrix b = Matrix::Identity(2, 2);
    const Vector zero = Vector::Zero(2);
    const Vector nan = Vector::Constant(2, std::nan(""));
    EXPECT_EQ(UpdateSecant(update, zero, Vector::Ones(2), b),
              SecantResult::kSkipped);
    EXPECT_EQ(UpdateSecant(update, Vector::Ones(2), nan, b),
              SecantResult::kSkipped);
    EXPECT_EQ(b, Matrix::Identity(2, 2));
  }
}

// A stage that moved by roundoff, while its gradient changed because the next
// one moved. Starting again from this step alone gives a singular matrix too.
TEST(UpdateSecantTest, SurvivesALargeChangeAcrossATinyStep) {
  Vector s = Vector::Zero(4), y = Vector::Zero(4);
  s.head(2).setConstant(-5.5511151231257827e-17);
  y.tail(2) << 0.023023830784774935, -0.0077835559642215335;
  Matrix b = Matrix::Identity(4, 4);
  EXPECT_EQ(UpdateSecant(SecantUpdate::kBfgs, s, y, b), SecantResult::kSkipped);
  EXPECT_EQ(b, 1e8 * Matrix::Identity(4, 4));
}

TEST(LimitedMemoryTest, EqualsTheUpdatesOneByOne) {
  std::mt19937 rng = SeededRandom(2);
  for (const SecantUpdate update : {SecantUpdate::kBfgs, SecantUpdate::kSr1}) {
    // SR1 with more steps than dimensions has dependent ones.
    LimitedMemory memory({.update = update, .memory = 4}, 9);
    const Matrix h = RandomHessian(9, 1.0, 2.0, rng);
    std::vector<Vector> steps;
    for (int k = 0; k < 12; ++k) {
      steps.push_back(std::pow(10.0, -k) * RandomVector(9, rng));
      const Vector y = h * steps.back();
      ASSERT_EQ(memory.Add(steps.back(), y), SecantResult::kUpdated);
      const int count = std::min(k + 1, 4);
      ASSERT_EQ(memory.num_steps(), count);
      Matrix b = memory.identity() * Matrix::Identity(9, 9);
      for (size_t i = steps.size() - count; i < steps.size(); ++i) {
        ASSERT_EQ(UpdateSecant(update, steps[i], h * steps[i], b),
                  SecantResult::kUpdated);
      }
      EXPECT_LT((Full(memory) - Full(b)).norm(), 1e-8 * b.norm());
      EXPECT_LT(SecantError(Full(memory), steps.back(), y), 1e-9);
    }
  }
}

TEST(LimitedMemoryTest, SurvivesNegativeCurvatureAndRepeatedSteps) {
  std::mt19937 rng = SeededRandom(3);
  for (const SecantUpdate update : {SecantUpdate::kBfgs, SecantUpdate::kSr1}) {
    for (const Index n : {1, 2, 5, 20}) {
      LimitedMemory memory({.update = update, .memory = 6}, n);
      const Matrix h = RandomHessian(n, -1.0, 100.0, rng);
      Vector s = RandomVector(n, rng);
      for (int k = 0; k < 300; ++k) {
        if (k % 3 != 0) s = RandomVector(n, rng);
        const Vector y = h * s;
        const SecantResult result = memory.Add(s, y);
        const Matrix b = Full(memory);
        ASSERT_TRUE(b.allFinite());
        if (update == SecantUpdate::kBfgs) {
          EXPECT_GT(SmallestEigenvalue(b), 0.0) << "n " << n << ", step " << k;
        }
        if (result == SecantResult::kUpdated && y.norm() > 0.0) {
          EXPECT_LT(SecantError(b, s, y), 1e-5) << "n " << n << ", step " << k;
        }
      }
    }
  }
}

// ---- Models ----

// Moves between random points, and compares with the change of the gradient of
// the whole Lagrangian.
class ModelTest {
 public:
  ModelTest(std::unique_ptr<Evaluator> evaluator, const Curvature& curvature)
      : evaluator_(std::move(evaluator)) {
    config_.curvature = curvature;
    evaluator_->StartSolve();
    const ProblemInfo& info = evaluator_->info();
    formulation_ = std::make_unique<Formulation>(
        &info,
        std::vector<RowTreatment>(info.num_rows, {.method = RowMethod::kExact}),
        std::vector<std::unique_ptr<ConstraintHandler>>());
    model_ = MakeHessianModel(config_, *evaluator_);
    state_.config = &config_;
    state_.evaluator = evaluator_.get();
    state_.formulation = formulation_.get();
    state_.hessian_model = model_.get();
    state_.Resize();
  }

  // Returns the relative error of B s = y after each of several moves.
  std::vector<double> SecantErrors(double step_size) {
    std::mt19937 rng = SeededRandom(4);
    const ProblemInfo& info = evaluator_->info();
    state_.current.iterate.x = 0.1 * RandomVector(info.num_points, rng);
    Start(&state_.current);
    EXPECT_TRUE(evaluator_->EvaluateDerivatives(state_.current.iterate.x));
    model_->Reset();
    std::vector<double> errors;
    for (int k = 0; k < 5; ++k) {
      Point& next = state_.trial;
      next.iterate = state_.current.iterate;
      next.iterate.x += step_size * RandomVector(info.num_points, rng);
      next.iterate.lambda = 0.1 * RandomVector(info.num_rows, rng);
      Start(&next);
      const Vector s = next.iterate.x - state_.current.iterate.x;
      // The first call may come twice.
      model_->BeforeMove(state_);
      model_->BeforeMove(state_);
      const Vector before = Gradient(next);
      EXPECT_TRUE(evaluator_->EvaluateDerivatives(next.iterate.x));
      const Vector y = Gradient(next) - before;
      std::swap(state_.current, state_.trial);
      model_->AfterMove(state_);
      errors.push_back(SecantError(Evaluate(), s, y));
    }
    return errors;
  }

 private:
  void Start(Point* at) {
    EXPECT_TRUE(evaluator_->EvaluateValues(at->iterate.x, &at->values));
    formulation_->UpdateSlacks(at->values, &at->iterate);
  }
  Vector Gradient(const Point& at) {
    Vector gradient = evaluator_->derivatives().gradient;
    evaluator_->derivatives().jacobian.TransposeMultiplyAdd(
        1.0, at.iterate.lambda, gradient);
    return gradient;
  }
  Matrix Evaluate() {
    HessianView view;
    EXPECT_TRUE(model_->Evaluate(state_, &view));
    const Index n = evaluator_->info().num_steps;
    Matrix b = view.identity * Matrix::Identity(n, n);
    if (view.matrix != nullptr) {
      b += Full(view.matrix->ToDense());
    }
    if (view.low_rank != nullptr) {
      b += view.low_rank->u * view.low_rank->sigma.asDiagonal() *
           view.low_rank->u.transpose();
    }
    return b;
  }

  SolverConfig config_;
  std::unique_ptr<Evaluator> evaluator_;
  std::unique_ptr<Formulation> formulation_;
  std::unique_ptr<HessianModel> model_;
  SolverState state_;
};

// Swings with a stiffness that is a parameter. Convex enough near zero.
OcpProblem Swing() {
  auto dynamics = [](auto&& x, auto&& u, auto&& p, auto&& next) {
    using std::sin;
    next[0] = x[0] + 0.1 * x[1];
    next[1] = x[1] + 0.1 * (u[0] - (1.0 + p[0]) * sin(x[0]));
  };
  auto cost = [](auto&& x, auto&& u, auto&& p, auto&& out) {
    out[0] = x[0] * x[0] + 2.0 * x[1] * x[1] + u[0] * u[0] +
             0.1 * x[0] * x[0] * x[0] * x[0] + p[0] * p[0] + x[1] * p[0];
  };
  auto last_cost = [](auto&& x, auto&& /*u*/, auto&& p, auto&& out) {
    out[0] = 3.0 * x[0] * x[0] + x[1] * x[1] + p[0] * p[0];
  };
  StageBuilder stage(Euclidean(2), /*num_controls=*/1, /*num_parameters=*/1);
  stage.SetDynamics(Autodiff(2, dynamics));
  stage.AddCost("cost", Autodiff(1, cost));
  StageBuilder last(Euclidean(2), /*num_controls=*/0, /*num_parameters=*/1);
  last.AddCost("cost", Autodiff(1, last_cost));
  OcpProblem problem(Eigen::Vector2d(0.5, 0.0));
  problem.AddStages(*stage.Build(), 8);
  problem.AddStages(*last.Build(), 1);
  return problem;
}

std::vector<Curvature> AllModels() {
  return {QuasiNewton{SecantUpdate::kBfgs}, QuasiNewton{SecantUpdate::kSr1},
          LBfgs{.update = SecantUpdate::kBfgs},
          LBfgs{.update = SecantUpdate::kSr1}};
}

TEST(HessianModelTest, MeetsTheSecantEquationOnADenseProblem) {
  FunctionNlp problem(3);
  problem.objective = [](const ConstVectorRef& x, VectorRef* g) {
    if (g != nullptr) {
      *g = 2.0 * x + 0.4 * x.array().cube().matrix();
      (*g)[0] += x[1];
      (*g)[1] += x[0];
    }
    return x.squaredNorm() + 0.1 * x.array().pow(4).sum() + x[0] * x[1];
  };
  problem.AddConstraint("ball", 1, -kInfinity, 1.0);
  problem.constraints = [](const ConstVectorRef& x, VectorRef c, MatrixRef* j) {
    c[0] = x.squaredNorm();
    if (j != nullptr) j->dense() = 2.0 * x.transpose();
  };
  for (const Curvature& curvature : AllModels()) {
    auto evaluator = MakeEvaluator(problem.Clone(), {});
    ASSERT_TRUE(evaluator.ok());
    ModelTest test(*std::move(evaluator), curvature);
    EXPECT_THAT(test.SecantErrors(0.1), Each(Lt(1e-6)));
  }
}

TEST(HessianModelTest, MeetsTheSecantEquationOnAControlProblem) {
  for (const Curvature& curvature : AllModels()) {
    auto evaluator = MakeEvaluator(Swing(), {});
    ASSERT_TRUE(evaluator.ok()) << evaluator.status();
    ModelTest test(*std::move(evaluator), curvature);
    std::vector<double> errors = test.SecantErrors(0.1);
    // The Lagrangian is convex, but after a few updates the curvature of B can
    // be five times that along a step in some stage. BFGS then damps the
    // update, which gives up the secant equation. SR1 never does.
    const auto* full = std::get_if<QuasiNewton>(&curvature);
    const auto* limited = std::get_if<LBfgs>(&curvature);
    const SecantUpdate update = full ? full->update : limited->update;
    if (update == SecantUpdate::kBfgs) {
      errors.erase(std::max_element(errors.begin(), errors.end()));
    }
    EXPECT_THAT(errors, Each(Lt(1e-6)));
  }
}

// ---- Solves ----

TEST(QuasiNewtonSolveTest, RosenbrockOnADisk) {
  for (const Curvature& curvature : AllModels()) {
    for (const MatrixLayout& layout :
         {MatrixLayout(DenseLayout{}), MatrixLayout(SparseLayout{})}) {
      const bool sparse = std::holds_alternative<SparseLayout>(layout);
      if (sparse && std::holds_alternative<QuasiNewton>(curvature)) continue;
      auto problem = std::make_unique<DiskRosenbrock>();
      if (sparse) {
        SparseLayout pattern;
        pattern.jacobian.nonzeros = {{0, 0}, {0, 1}};
        pattern.hessian.nonzeros = {{0, 0}, {1, 0}, {1, 1}};
        problem->mutable_structure().layout = pattern;
      }
      SolverConfig config = presets::InteriorPoint();
      config.curvature = curvature;
      auto solver = Solver::Create(std::move(problem), config);
      ASSERT_TRUE(solver.ok()) << solver.status();
      const SolveResult result = solver->Solve(Eigen::Vector2d(-1.2, 1.0));
      EXPECT_EQ(result.status, SolveStatus::kConverged)
          << curvature.index() << " sparse " << sparse;
      // The multiplier of the active disk is zero, so the barrier keeps the
      // point about sqrt(mu) away.
      EXPECT_LT((result.solution.x - Vector::Ones(2)).norm(), 5e-3);
      EXPECT_LT(result.stats.iterations, 100);
    }
  }
}

// Steps and gradients at different points use different tangent spaces.
TEST(QuasiNewtonSolveTest, Orientations) {
  // Two frames with preferred directions that disagree, linked to each other.
  const auto cost = [](auto&& p, auto&& q, auto&& out) {
    // The last column of the rotation matrix of (x, y, z, w).
    const auto axis = [](auto&& r, int i) {
      return i == 0   ? 2.0 * (r[0] * r[2] + r[1] * r[3])
             : i == 1 ? 2.0 * (r[1] * r[2] - r[0] * r[3])
                      : 1.0 - 2.0 * (r[0] * r[0] + r[1] * r[1]);
    };
    out[0] = 0.0 * p[0];
    for (int i = 0; i < 4; ++i) out[0] += 0.1 * (p[i] - q[i]) * (p[i] - q[i]);
    out[0] -= 3.0 * axis(p, 0) + axis(p, 1) + 2.0 * axis(q, 1) + p[2] * q[3];
  };
  double objective = 0.0;
  for (const Curvature& curvature :
       {Curvature(ExactHessian{}), Curvature(LBfgs{}),
        Curvature(LBfgs{.update = SecantUpdate::kSr1})}) {
    NlpBuilder builder;
    const BlockId a = builder.AddVariables(UnitQuaternion());
    const BlockId b = builder.AddVariables(UnitQuaternion());
    builder.AddObjective("cost", Autodiff(1, cost), {a, b});
    SolverConfig config = presets::InteriorPoint();
    config.curvature = curvature;
    auto solver = Solver::Create(builder.Build(), config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    Vector x(8);
    x << 0.1, 0.2, 0.3, 0.9, -0.2, 0.1, 0.1, 0.9;
    x.head(4).normalize();
    x.tail(4).normalize();
    const SolveResult result = solver->Solve(x);
    EXPECT_EQ(result.status, SolveStatus::kConverged) << curvature.index();
    EXPECT_LT(result.stats.iterations, 50);
    if (std::holds_alternative<ExactHessian>(curvature)) {
      objective = result.objective;
    }
    EXPECT_NEAR(result.objective, objective, 1e-6);
  }
}

TEST(QuasiNewtonSolveTest, ControlProblem) {
  double objective = 0.0;
  for (const Curvature& curvature :
       {Curvature(ExactHessian{}), Curvature(QuasiNewton{SecantUpdate::kBfgs}),
        Curvature(QuasiNewton{SecantUpdate::kSr1}),
        Curvature(LBfgs{.update = SecantUpdate::kBfgs}),
        Curvature(LBfgs{.update = SecantUpdate::kSr1})}) {
    SolverConfig config = presets::InteriorPoint();
    config.curvature = curvature;
    if (std::holds_alternative<LBfgs>(curvature)) config.subproblem = Ldl{};
    OcpProblem problem = Swing();
    const Trajectory guess = problem.MakeTrajectory();
    auto solver = Solver::Create(std::move(problem), config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    const SolveResult result = solver->Solve(guess);
    EXPECT_EQ(result.status, SolveStatus::kConverged) << curvature.index();
    if (std::holds_alternative<ExactHessian>(curvature)) {
      objective = result.objective;
    }
    EXPECT_NEAR(result.objective, objective, 1e-6);
    EXPECT_LT(result.stats.iterations, 20);
  }
}

}  // namespace
}  // namespace talweg
