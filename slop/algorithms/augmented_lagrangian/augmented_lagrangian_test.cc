#include "slop/algorithms/augmented_lagrangian/augmented_lagrangian.h"

#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "slop/algorithms/function_nlp_test_util.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/nlp_builder.h"
#include "slop/problem/test_problems_test_util.h"
#include "slop/solver/convergence.h"
#include "slop/solver/newton.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace slop {
namespace {

const Eigen::Vector4d kHs071Start(1.0, 5.0, 5.0, 1.0);

SolverConfig WithHandling(const Handling& handling) {
  SolverConfig config = presets::ProximalAl();
  config.curvature = ExactHessian{};
  config.equalities = handling;
  config.inequalities = handling;
  return config;
}

SolveResult SolveFrom(std::unique_ptr<Nlp> problem, const SolverConfig& config,
                      const Eigen::VectorXd& start) {
  auto solver = Solver::Create(std::move(problem), config);
  EXPECT_TRUE(solver.ok()) << solver.status();
  if (!solver.ok()) return {};
  return solver->Solve(start);
}

TEST(AugmentedLagrangianTest, EveryVariantSolvesHs071) {
  // Not a least-squares problem: without its constraints' curvature, LM takes
  // over a hundred iterations.
  SolverConfig exact_lm = presets::LevenbergMarquardt();
  exact_lm.curvature = ExactHessian{};
  SolverConfig mixed = WithHandling(AugmentedLagrangian{});
  mixed.equalities = Exact{};
  const std::vector<std::pair<std::string, SolverConfig>> configs = {
      {"augmented Lagrangian", WithHandling(AugmentedLagrangian{})},
      {"exact equalities", mixed},

      {"LM, exact Hessian", exact_lm}};
  for (const auto& [name, config] : configs) {
    SCOPED_TRACE(name);
    const SolveResult result =
        SolveFrom(std::make_unique<Hs071>(), config, kHs071Start);
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_NEAR(result.objective, 17.0140173, 1e-4);
    EXPECT_NEAR(result.solution.lambda[0], -0.5523, 1e-3);
    EXPECT_NEAR(result.solution.lambda[1], 0.1615, 1e-3);
    EXPECT_NEAR(result.solution.z[0], -1.0879, 1e-3);
  }
}

// The violation is almost flat here, but so small that a step of 50 removes it.
TEST(AugmentedLagrangianTest, SmallViolationsNeedAFlatterSlope) {
  for (const double slope : {8e-6, 1e-9}) {
    NlpBuilder builder;
    const BlockId x = builder.AddVariables(1);
    builder.AddConstraint(
        "line",
        Autodiff(1, [=](auto&& x, auto&& out) { out[0] = slope * x[0]; }),
        Equal(4e-4), {x});
    auto evaluator = *MakeEvaluator(builder.Build(), {});
    evaluator->StartSolve();
    const ProblemInfo& info = evaluator->info();
    Point point;
    point.iterate.x = Eigen::VectorXd::Zero(1);
    ASSERT_TRUE(evaluator->EvaluateValues(point.iterate.x, &point.values));
    ASSERT_TRUE(evaluator->EvaluateDerivatives(point.iterate.x));
    KktResiduals residuals;
    residuals.primal = 4e-4;
    EXPECT_EQ(IsInfeasibleStationary(info, point, evaluator->derivatives(),
                                     residuals, {}),
              slope < 1e-8);
  }
}

// minimize (x - 3)^2 / 2 subject to x <= 1. The hard multiplier is 2.
std::unique_ptr<Nlp> Pull(std::optional<Penalty> soft) {
  auto problem = std::make_unique<FunctionNlp>(1);
  problem->AddConstraint("limit", 1, -kInfinity, 1.0, std::move(soft));
  problem->layout.hessian = DerivativeSource::kAnalytic;
  problem->objective = [](const ConstVectorRef& x, VectorRef* g) {
    if (g != nullptr) (*g)[0] = x[0] - 3.0;
    return 0.5 * (x[0] - 3.0) * (x[0] - 3.0);
  };
  problem->constraints = [](const ConstVectorRef& x, VectorRef c,
                            MatrixRef* j) {
    c[0] = x[0];
    if (j != nullptr) (*j)(0, 0) = 1.0;
  };
  problem->hessian = [](const ConstVectorRef&, double s, const ConstVectorRef&,
                        MatrixRef h) { h(0, 0) = s; };
  return problem;
}

TEST(AugmentedLagrangianTest, SoftRows) {
  const Eigen::VectorXd start = Eigen::VectorXd::Zero(1);
  for (const SolverConfig& config :
       {WithHandling(AugmentedLagrangian{}), presets::LevenbergMarquardt()}) {
    const auto expect = [&](std::optional<Penalty> soft, double x,
                            double lambda) {
      const SolveResult r = SolveFrom(Pull(std::move(soft)), config, start);
      EXPECT_EQ(r.status, SolveStatus::kConverged);
      EXPECT_NEAR(r.solution.x[0], x, 1e-6);
      EXPECT_NEAR(r.solution.lambda[0], lambda, 1e-6);
    };
    expect(std::nullopt, 1.0, 2.0);
    expect(L1Penalty{.weight = 5.0}, 1.0, 2.0);  // Exact: acts as hard.
    expect(L1Penalty{.weight = 0.5}, 2.5, 0.5);  // At its limit.
    expect(L2Penalty{.weight = 3.0}, 1.5, 1.5);  // 3 - x = 3 (x - 1).
  }
}

// The point of the unit circle that is closest to (2, 1), from close to its
// center. There the constraint's curvature outweighs that of the cost.
TEST(AugmentedLagrangianTest, FallsBackToGaussNewtonIfThereAreResiduals) {
  const auto solve = [](bool residuals, HessianFallback fall_back,
                        bool with_multipliers = false) {
    NlpBuilder builder;
    const BlockId x = builder.AddVariables(2);
    if (residuals) {
      builder.AddResidual("distance",
                          Autodiff(2,
                                   [](auto&& x, auto&& out) {
                                     out[0] = x[0] - 2.0;
                                     out[1] = x[1] - 1.0;
                                   }),
                          LeastSquares{}, {x});
    } else {
      builder.AddObjective("distance",
                           Autodiff(1,
                                    [](auto&& x, auto&& out) {
                                      out[0] =
                                          0.5 * (x[0] - 2.0) * (x[0] - 2.0) +
                                          0.5 * (x[1] - 1.0) * (x[1] - 1.0);
                                    }),
                           {x});
    }
    builder.AddConstraint(
        "circle",
        Autodiff(1, [](auto&& x,
                       auto&& out) { out[0] = x[0] * x[0] + x[1] * x[1]; }),
        Equal(1.0), {x});
    SolverConfig config = presets::ProximalAl();
    config.curvature = ExactHessian{.fall_back = fall_back};
    auto solver = Solver::Create(builder.Build(), config);
    EXPECT_TRUE(solver.ok()) << solver.status();
    Trajectory guess;
    guess.x = Eigen::Vector2d(0.1, 0.1);
    if (with_multipliers) guess.lambda = Eigen::VectorXd::Zero(1);
    const SolveResult result = solver->Solve(guess);
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_NEAR(result.solution.x[0], 2.0 / std::sqrt(5.0), 1e-6);
    EXPECT_NEAR(result.solution.x[1], 1.0 / std::sqrt(5.0), 1e-6);
    return result.stats.max_regularization;
  };
  using enum HessianFallback;
  EXPECT_EQ(solve(true, kGaussNewton), 0.0);
  EXPECT_GT(solve(true, kShift), 0.0);
  EXPECT_GT(solve(false, kShift), 0.0);
  EXPECT_EQ(solve(false, kGaussNewton), solve(false, kShift));
  // Warm starts keep the curvature that their multipliers weight.
  EXPECT_GT(solve(true, kGaussNewton, true), 0.0);
  EXPECT_EQ(solve(true, kGaussNewton, true), solve(true, kShift, true));
}

// Records the largest penalty at the start.
class FirstPenalty : public Observer {
 public:
  Action OnIteration(const IterationView& view) override {
    if (view.iteration == 0) rho = view.rho;
    return Action::kContinue;
  }
  double rho = 0.0;
};

// A linear least-squares problem with a constraint, in other units: the
// residuals are multiplied by r, the constraint by c, and variable j is the old
// one divided by x[j].
double PenaltyInUnits(double r, double c, const Eigen::Vector3d& x,
                      double given = 0.0) {
  Eigen::Matrix<double, 4, 3> a;
  a << 1, 2, 0, 0, 3, 1, 4, 0, 1, 1, 1, 1;
  NlpBuilder builder;
  const BlockId all = builder.AddVariables(3);
  builder.AddResidual("fit",
                      Autodiff(4,
                               [=](auto&& y, auto&& out) {
                                 for (int i = 0; i < 4; ++i) {
                                   out[i] = y[0] * (r * a(i, 0) * x[0]) - r;
                                   for (int j = 1; j < 3; ++j) {
                                     out[i] += y[j] * (r * a(i, j) * x[j]);
                                   }
                                 }
                               }),
                      LeastSquares{}, {all});
  builder.AddConstraint("sum",
                        Autodiff(1,
                                 [=](auto&& y, auto&& out) {
                                   out[0] = y[0] * (c * x[0]) +
                                            y[1] * (c * x[1]) +
                                            y[2] * (c * x[2]);
                                 }),
                        Equal(3.0 * c), {all});
  SolverConfig config = presets::LevenbergMarquardt();
  config.scaling = NoScaling{};
  config.equalities = AugmentedLagrangian{.initial_penalty = given};
  auto solver = Solver::Create(builder.Build(), config);
  EXPECT_TRUE(solver.ok()) << solver.status();
  if (!solver.ok()) return 0.0;
  auto observer = std::make_shared<FirstPenalty>();
  solver->AddObserver(observer);
  const SolveResult result = solver->Solve(Eigen::VectorXd::Zero(3));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  return observer->rho;
}

TEST(AugmentedLagrangianTest, TheFirstPenaltyDoesNotDependOnUnits) {
  const Eigen::Vector3d ones = Eigen::Vector3d::Ones();
  const double rho = PenaltyInUnits(1.0, 1.0, ones);
  // H has the diagonal 18, 14, 3.
  EXPECT_NEAR(rho, 100.0 / (1.0 / 18 + 1.0 / 14 + 1.0 / 3), 1e-9 * rho);
  EXPECT_NEAR(PenaltyInUnits(1.0, 1.0, {1e-2, 10.0, 3.0}), rho, 1e-9 * rho);
  EXPECT_NEAR(PenaltyInUnits(20.0, 1.0, ones), 400.0 * rho, 1e-6 * rho);
  EXPECT_NEAR(PenaltyInUnits(1.0, 0.1, ones), 100.0 * rho, 1e-6 * rho);
  EXPECT_NEAR(PenaltyInUnits(5.0, 2.0, {0.1, 1.0, 4.0}), 25.0 / 4.0 * rho,
              1e-6 * rho);
  // One in the configuration wins.
  EXPECT_EQ(PenaltyInUnits(1.0, 1.0, ones, 7.0), 7.0);
}

// A penalty on bounds can balance a penalty on rows outside of the bounds,
// although every constraint can hold inside. Hock and Schittkowski's problem 33
// has such a point at x = (sqrt(2), 0, -1.32).
TEST(AugmentedLagrangianTest, LeavingTheBoundsDoesNotProveInfeasibility) {
  NlpBuilder builder;
  const BlockId x = builder.AddVariables(
      3, {.lower = Eigen::Vector3d::Zero(),
          .upper = Eigen::Vector3d(kInfinity, kInfinity, 5.0)});
  builder.AddObjective(
      "cost",
      Autodiff(1,
               [](auto&& x, auto&& out) {
                 out[0] = (x[0] - 1.0) * (x[0] - 2.0) * (x[0] - 3.0) + x[2];
               }),
      {x});
  builder.AddConstraint("cone",
                        Autodiff(1,
                                 [](auto&& x, auto&& out) {
                                   out[0] =
                                       x[2] * x[2] - x[1] * x[1] - x[0] * x[0];
                                 }),
                        {.lower = 0.0}, {x});
  builder.AddConstraint("sphere",
                        Autodiff(1,
                                 [](auto&& x, auto&& out) {
                                   out[0] = x[0] * x[0] + x[1] * x[1] +
                                            x[2] * x[2] - 4.0;
                                 }),
                        {.lower = 0.0}, {x});
  const SolveResult result = SolveFrom(builder.Build(), presets::ProximalAl(),
                                       Eigen::Vector3d(0.0, 0.0, 3.0));
  EXPECT_NE(result.status, SolveStatus::kLocallyInfeasible);
}

// Hock and Schittkowski's problem 97 has the same trap.
TEST(AugmentedLagrangianTest, DoesNotCallHs097Infeasible) {
  NlpBuilder builder;
  const Eigen::VectorXd upper{{0.31, 0.046, 0.068, 0.042, 0.028, 0.0134}};
  const BlockId x = builder.AddVariables(
      6, {.lower = Eigen::VectorXd::Zero(6), .upper = upper});
  builder.AddObjective("cost",
                       Autodiff(1,
                                [](auto&& x, auto&& out) {
                                  out[0] = 4.3 * x[0] + 31.8 * x[1] +
                                           63.3 * x[2] + 15.8 * x[3] +
                                           68.5 * x[4] + 4.7 * x[5];
                                }),
                       {x});
  const Eigen::Vector4d lower(32.97, 25.12, -29.08, -78.02);
  builder.AddConstraint(
      "rows",
      Autodiff(4,
               [](auto&& x, auto&& out) {
                 out[0] = 17.1 * x[0] + 38.2 * x[1] + 204.2 * x[2] +
                          212.3 * x[3] + 623.4 * x[4] + 1495.5 * x[5] -
                          169.0 * x[0] * x[2] - 3580.0 * x[2] * x[4] -
                          3810.0 * x[3] * x[4] - 18500.0 * x[3] * x[5] -
                          24300.0 * x[4] * x[5];
                 out[1] = 17.9 * x[0] + 36.8 * x[1] + 113.9 * x[2] +
                          169.7 * x[3] + 337.8 * x[4] + 1385.2 * x[5] -
                          139.0 * x[0] * x[2] - 2450.0 * x[3] * x[4] -
                          16600.0 * x[3] * x[5] - 17200.0 * x[4] * x[5];
                 out[2] = -273.0 * x[1] - 70.0 * x[3] - 819.0 * x[4] +
                          26000.0 * x[3] * x[4];
                 out[3] = 159.9 * x[0] - 311.0 * x[1] + 587.0 * x[3] +
                          391.0 * x[4] + 2198.0 * x[5] - 14000.0 * x[0] * x[5];
               }),
      {.lower = lower}, {x});
  // Roundoff decides how long it follows a narrow valley. The default of 200
  // iterations is too few for 0.3% of the starts within 1e-14 of this one on a
  // Mac, where 400 are enough for all, and for a quarter to a third on Linux.
  SolverConfig config = presets::ProximalAl();
  config.max_iterations = 1000;
  const SolveResult result =
      SolveFrom(builder.Build(), config, Eigen::VectorXd::Zero(6));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_LE(result.objective, 4.1);  // The best is 3.136.
}

TEST(AugmentedLagrangianTest, FindsRowsThatContradictBounds) {
  // x >= 0 and x = -1. The penalties meet halfway, at -0.5.
  auto problem = Pull({});
  auto& layout = static_cast<FunctionNlp&>(*problem).layout;
  layout.constraints[0].lower[0] = layout.constraints[0].upper[0] = -1.0;
  layout.x_lower = Eigen::VectorXd::Zero(1);
  layout.x_upper = Eigen::VectorXd::Constant(1, kInfinity);
  const SolveResult result =
      SolveFrom(std::move(problem), presets::ProximalAl(),
                Eigen::VectorXd::Constant(1, 2.0));
  EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible);
  EXPECT_EQ(result.solution.x[0], 0.0);
  EXPECT_EQ(result.residuals.primal, 1.0);
}

// The objective pulls x from its start, close to the root at -2.1, over a hill
// of the violation, into a valley at x = 1 that stays 1 above zero.
TEST(AugmentedLagrangianTest, ReturnsFromACornerWithoutFeasiblePoints) {
  NlpBuilder builder;
  const BlockId x = builder.AddVariables(1);
  builder.AddObjective(
      "pull", Autodiff(1, [](auto&& x, auto&& out) { out[0] = -200.0 * x[0]; }),
      {x});
  builder.AddConstraint("cubic",
                        Autodiff(1,
                                 [](auto&& x, auto&& out) {
                                   out[0] =
                                       x[0] * x[0] * x[0] - 3.0 * x[0] + 3.0;
                                 }),
                        {.lower = 0.0, .upper = 0.0}, {x});
  SolverConfig config = presets::ProximalAl();
  config.equalities = AugmentedLagrangian{.initial_penalty = 10.0};
  const SolveResult result =
      SolveFrom(builder.Build(), config, Eigen::VectorXd::Constant(1, -1.9));
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.x[0], -2.1038, 1e-4);
}

// The pieces of one iteration, to look at steps that Solver hides.
class HandlerTest : public ::testing::Test {
 protected:
  void Start(std::unique_ptr<Nlp> problem, const SolverConfig& config,
             const Eigen::VectorXd& x, const Eigen::VectorXd& lambda) {
    config_ = config;
    evaluator_ = *MakeEvaluator(std::move(problem), {});
    evaluator_->StartSolve();
    const ProblemInfo& info = evaluator_->info();
    std::vector<RowTreatment> treatments = AssignTreatments(info, config);
    std::vector<std::unique_ptr<ConstraintHandler>> handlers;
    handlers.push_back(
        MakeAugmentedLagrangianHandler(config_, info, treatments));
    formulation_ =
        std::make_unique<Formulation>(&info, treatments, std::move(handlers));
    kkt_solver_ = MakeReferenceKktSolver();
    hessian_ = MakeHessianModel(config_, *evaluator_);
    step_solver_ = MakeKktStepSolver(config_, *evaluator_);
    applier_ = MakeLinearStep();
    state_.config = &config_;
    state_.evaluator = evaluator_.get();
    state_.kkt_solver = kkt_solver_.get();
    state_.stats = &stats_;
    state_.observers = &observers_;
    state_.ledger = &ledger_;
    state_.formulation = formulation_.get();
    state_.hessian_model = hessian_.get();
    state_.step_solver = step_solver_.get();
    state_.applier = applier_.get();
    state_.Resize();

    Point& at = state_.current;
    at.iterate.x = x;
    at.iterate.lambda = lambda;
    formulation_->PreparePoint(nullptr, &at.iterate);
    ASSERT_TRUE(evaluator_->EvaluateValues(x, &at.values));
    // A warm start, so that estimates are not zero.
    Trajectory warm(x);
    formulation_->Initialize(&warm, at.values, &at.iterate);
    ASSERT_TRUE(evaluator_->EvaluateDerivatives(x));
    at.measures = formulation_->Measure(at.iterate, at.values);
  }

  void ComputeStep(double damping = 0.0) {
    ASSERT_EQ(step_solver_->Prepare(state_), StepStatus::kOk);
    ASSERT_EQ(step_solver_->Compute({.damping = damping}, state_, &state_.step),
              StepStatus::kOk);
  }

  // phi after a step of length alpha, minus phi now.
  double Change(double alpha) {
    EXPECT_TRUE(EvaluateTrial(state_, state_.step, alpha, alpha));
    return state_.trial.measures.objective - state_.current.measures.objective;
  }

  SolverConfig config_;
  SolveStats stats_;
  ObserverList observers_;
  TimeLedger ledger_;
  std::unique_ptr<Evaluator> evaluator_;
  std::unique_ptr<Formulation> formulation_;
  std::unique_ptr<KktSolver> kkt_solver_;
  std::unique_ptr<HessianModel> hessian_;
  std::unique_ptr<StepSolver> step_solver_;
  std::unique_ptr<StepApplier> applier_;
  SolverState state_;
};

TEST_F(HandlerTest, TheModelIsTheDerivativeOfPhi) {
  for (const std::optional<Penalty>& soft :
       {std::optional<Penalty>(), std::optional<Penalty>(L1Penalty{3.0}),
        std::optional<Penalty>(L1Penalty{0.3}),
        std::optional<Penalty>(L2Penalty{2.0})}) {
    for (const double x0 : {1.5, 0.5, 4.0}) {
      auto problem = std::make_unique<Hs071>();
      problem->mutable_structure().constraints[0].soft = soft;
      Start(std::move(problem), WithHandling(AugmentedLagrangian{}),
            Eigen::Vector4d(x0, 4.0, 5.5, 1.2), Eigen::Vector2d(-0.4, 0.2));
      ComputeStep();
      const StepModel& model = state_.step.model;
      EXPECT_LT(model.linear, 0.0);
      const double alpha = 1e-6;
      EXPECT_NEAR((Change(alpha) - Change(-alpha)) / (2.0 * alpha),
                  model.linear, 1e-5 * (1.0 + std::abs(model.linear)));
    }
  }
}

// On a linear problem the model is exact as long as the active set stays, and
// the step ends with multipliers equal to their targets.
TEST_F(HandlerTest, TheModelIsExactWithoutCurvature) {
  Start(Pull(std::nullopt), WithHandling(AugmentedLagrangian{}),
        Eigen::VectorXd::Constant(1, 2.0), Eigen::VectorXd::Constant(1, 0.3));
  ComputeStep();
  EXPECT_NEAR(Change(1.0), -state_.step.model.Decrease(1.0), 1e-12);
  EXPECT_NEAR(Change(0.3), -state_.step.model.Decrease(0.3), 1e-12);
}

}  // namespace
}  // namespace slop
