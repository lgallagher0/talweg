// Claims about a solve must hold: converged only at solutions, and infeasible
// only where no small step reduces the violation.

#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"
#include "slop/algorithms/function_nlp_test_util.h"
#include "slop/core/random_test_util.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/nlp_builder.h"
#include "slop/problem/stage_builder.h"
#include "slop/solver/config_test_util.h"
#include "slop/solver/convergence.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace slop {
namespace {

struct Method {
  std::string name;
  SolverConfig config;
};

std::vector<Method> Methods() {
  return {{"InteriorPoint", presets::InteriorPoint()},
          {"PenalizedInteriorPoint", PenalizedInteriorPoint()},
          {"ProximalAl", presets::ProximalAl()},
          {"LevenbergMarquardt", presets::LevenbergMarquardt()},
          {"FilterSqp", presets::FilterSqp()},
          {"FunnelSqp", presets::FunnelSqp()},
          {"Slp", presets::Slp()},
          {"Slqp", presets::Slqp()}};
}

TEST(ClaimsTest, AnUndefinedResidualIsNotSmall) {
  KktResiduals residuals;
  residuals.dual = std::nan("");
  EXPECT_FALSE(Passes(residuals, {}));
}

// The gradient of an inner problem is roundoff next to this large residual,
// while the penalty still lets x_0 leave its bound.
TEST(ClaimsTest, LevenbergMarquardtDoesNotConvergeOutsideOfBounds) {
  NlpBuilder builder;
  const Eigen::Vector2d upper(1.0, kInfinity);
  const BlockId x =
      builder.AddVariables(2, {.lower = -kInfinity, .upper = upper});
  builder.AddResidual("pull",
                      Autodiff(3,
                               [](auto&& x, auto&& out) {
                                 out[0] = x[0] - 2.0;
                                 out[1] = x[1] - 1e9;
                                 out[2] = 1e6 + 0.0 * x[0];
                               }),
                      LeastSquares{}, {x});
  SolverConfig config = presets::LevenbergMarquardt();
  config.inequalities =
      AugmentedLagrangian{.initial_penalty = 0.1, .growth = 2.0};
  auto solver = Solver::Create(builder.Build(), config);
  ASSERT_TRUE(solver.ok()) << solver.status();
  const SolveResult result = solver->Solve(Eigen::Vector2d(0.0, 0.0));
  // Roundoff in the objective hides the rest of the way.
  EXPECT_NE(result.status, SolveStatus::kConverged);
  EXPECT_GT(result.residuals.primal, 1e-3);
}

// The target is far, so that methods are stopped on their way. Coordinate 0 of
// the first state is free, though row 0 holds another one.
TEST(ClaimsTest, AFreeInitialCoordinateCanReduceTheViolation) {
  StageBuilder running(Euclidean(2), 1);
  running.SetDynamics(Autodiff(2, [](auto&& x, auto&& u, auto&& out) {
    out[0] = x[0];
    out[1] = x[1] + u[0];
  }));
  running.AddResidual("effort", Autodiff(1, [](auto&&, auto&& u, auto&& out) {
                        out[0] = u[0];
                      }));
  StageBuilder last(Euclidean(2), 0);
  last.AddConstraint(
      "target",
      Autodiff(1, [](auto&& x, auto&&, auto&& out) { out[0] = x[0] - 1e7; }),
      Equal(0.0));
  OcpProblem problem(Eigen::Vector2d(0.0, 0.0));
  problem.AddStages(*running.Build(), 3);
  problem.AddStages(*last.Build(), 1);
  problem.FreeInitialState({0});
  for (Method& method : Methods()) {
    SCOPED_TRACE(method.name);
    method.config.max_iterations = 15;
    auto solver = Solver::Create(problem.Clone(), method.config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    EXPECT_NE(solver->Solve(solver->MakeTrajectory()).status,
              SolveStatus::kLocallyInfeasible);
  }
}

// A slope of 1e-6 is flat for steps of size 1, but not if x is about 1e6.
TEST(ClaimsTest, TypicalSizesDecideWhatIsFlat) {
  for (Method& method : Methods()) {
    SCOPED_TRACE(method.name);
    NlpBuilder builder;
    const BlockId x = builder.AddVariables(1);
    const auto line =
        Autodiff(1, [](auto&& x, auto&& out) { out[0] = 1e-6 * x[0]; });
    builder.AddResidual("size", line, LeastSquares{}, {x});
    builder.AddConstraint("line", line, Equal(1.0), {x});
    method.config.scaling = UserScaling{.variables = {1e6}};
    auto solver = Solver::Create(builder.Build(), method.config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    const SolveResult result = solver->Solve(Eigen::VectorXd::Zero(1));
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_NEAR(result.solution.x[0], 1e6, 10.0);
  }
}

// Without that knowledge, a method may give up, but not claim that nothing
// satisfies the constraint.
TEST(ClaimsTest, ASmallSlopeIsNoProofOfInfeasibility) {
  for (Method& method : Methods()) {
    SCOPED_TRACE(method.name);
    NlpBuilder builder;
    const BlockId x = builder.AddVariables(1);
    builder.AddConstraint(
        "line", Autodiff(1, [](auto&& x, auto&& out) { out[0] = 1e-6 * x[0]; }),
        Equal(1.0), {x});
    method.config.scaling = NoScaling{};
    auto solver = Solver::Create(builder.Build(), method.config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    const SolveResult result = solver->Solve(Eigen::VectorXd::Zero(1));
    EXPECT_NE(result.status, SolveStatus::kLocallyInfeasible);
  }
}

// The convergence test looks at equal bounds in another way than at others. If
// it does not notice that bounds differ now, this converges at x = (-5, 8).
TEST(ClaimsTest, BoundsMayDifferLaterButNotBeNaN) {
  const auto make = [] {
    auto problem = std::make_unique<FunctionNlp>(2);
    problem->layout.x_lower = Eigen::Vector2d(1.0, -10.0);
    problem->layout.x_upper = Eigen::Vector2d(1.0, 10.0);
    problem->AddConstraint("sum", 1, 3.0, 3.0);
    problem->layout.hessian = DerivativeSource::kAnalytic;
    problem->objective = [](const ConstVectorRef& x, VectorRef* g) {
      if (g != nullptr) *g = x;
      return 0.5 * x.squaredNorm();
    };
    problem->constraints = [](const ConstVectorRef& x, VectorRef c,
                              MatrixRef* j) {
      c[0] = x[0] + x[1];
      if (j != nullptr) (*j)(0, 0) = (*j)(0, 1) = 1.0;
    };
    problem->hessian = [](const ConstVectorRef&, double s,
                          const ConstVectorRef&,
                          MatrixRef h) { h(0, 0) = h(1, 1) = s; };
    return problem;
  };
  const double nan = std::nan("");
  for (const Method& method : Methods()) {
    for (int change = 0; change < 4; ++change) {
      SCOPED_TRACE(method.name + ", change " + std::to_string(change));
      auto solver = Solver::Create(make(), method.config);
      ASSERT_TRUE(solver.ok()) << solver.status();
      const Eigen::Vector2d guess(0.5, 0.5);
      NlpStructure& s = solver->nlp<FunctionNlp>().layout;
      // Other values are fine.
      s.x_lower[0] = s.x_upper[0] = 2.0;
      const SolveResult good = solver->Solve(guess);
      EXPECT_EQ(good.status, SolveStatus::kConverged);
      EXPECT_NEAR(good.solution.x[1], 1.0, 1e-5);
      if (change == 0) s.x_lower[0] = -5.0;
      if (change == 1) s.constraints[0].upper[0] = 100.0;
      if (change == 2) s.x_upper[1] = nan;
      if (change == 3) {
        s.constraints[0].lower[0] = s.constraints[0].upper[0] = nan;
      }
      const SolveResult result = solver->Solve(guess);
      if (change >= 2) {
        EXPECT_EQ(result.status, SolveStatus::kNumericalFailure);
        continue;
      }
      EXPECT_EQ(result.status, SolveStatus::kConverged);
      EXPECT_NEAR(result.solution.x[0], change == 0 ? 1.5 : 2.0, 1e-5);
      EXPECT_NEAR(result.solution.x[1], change == 0 ? 1.5 : 1.0, 1e-5);
    }
  }
}

// At zero, a quaternion has no direction to turn to, so every gradient
// vanishes.
TEST(ClaimsTest, AGuessMustBeAPointOfTheManifold) {
  for (const Method& method : Methods()) {
    SCOPED_TRACE(method.name);
    NlpBuilder builder;
    const BlockId q = builder.AddVariables(UnitQuaternion());
    builder.AddResidual(
        "turn", Autodiff(1, [](auto&& q, auto&& out) { out[0] = q[0] - 0.6; }),
        LeastSquares{}, {q});
    auto solver = Solver::Create(builder.Build(), method.config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    EXPECT_EQ(solver->Solve(solver->MakeTrajectory()).status,
              SolveStatus::kNumericalFailure);
    const SolveResult good = solver->Solve(Eigen::Vector4d(0.0, 0.0, 0.0, 1.0));
    EXPECT_EQ(good.status, SolveStatus::kConverged);
    EXPECT_NEAR(good.solution.x[0], 0.6, 1e-5);
  }
}

// min |x - 3|^2 / 2 with bounds on x_0 and on the sum. A sparse problem.
class Boxed final : public Nlp {
 public:
  Boxed() {
    layout.num_variables = 2;
    layout.x_lower = Eigen::Vector2d(0.0, -kInfinity);
    layout.x_upper = Eigen::Vector2d(1.0, kInfinity);
    layout.constraints = {{.name = "sum",
                           .lower = Eigen::VectorXd::Zero(1),
                           .upper = Eigen::VectorXd::Constant(1, 4.0),
                           .soft = {}}};
    layout.residuals = {{.name = "pull", .size = 2, .loss = {}}};
    layout.hessian = DerivativeSource::kAnalytic;
    layout.layout = SparseLayout{.jacobian = {{{0, 0}, {0, 1}}},
                                 .residual_jacobian = {{{0, 0}, {1, 1}}},
                                 .hessian = {{{1, 1}}}};
  }
  const NlpStructure& structure() const override { return layout; }
  void Residuals(const ConstVectorRef& x, VectorRef r, MatrixRef* j) override {
    r = x.array() - 3.0;
    if (mistake == "residual") r[1] = std::nan("");
    if (j != nullptr) (*j)(0, 0) = (*j)(1, 1) = 1.0;
    if (j != nullptr && mistake == "outside") (*j)(0, 1) = 1.0;
  }
  double Objective(const ConstVectorRef&, VectorRef* gradient) override {
    if (gradient != nullptr && mistake == "gradient") {
      (*gradient)[1] = kInfinity;
    }
    return mistake == "objective" ? kInfinity : 0.0;
  }
  void Constraints(const ConstVectorRef& x, VectorRef c,
                   MatrixRef* j) override {
    c[0] = x[0] + x[1];
    if (mistake == "row") c[0] = std::nan("");
    if (j == nullptr) return;
    (*j)(0, 0) = 1.0;
    (*j)(0, 1) = mistake == "jacobian" ? std::nan("") : 1.0;
  }
  void LagrangianHessian(const ConstVectorRef&, double, const ConstVectorRef&,
                         MatrixRef h) override {
    h(1, 1) = mistake == "hessian" ? std::nan("") : 0.0;
  }

  NlpStructure layout;
  std::string mistake;
};

// The convergence test compares a value with one bound, then with the other.
// Unless crossed bounds are caught first, a penalty method can pass it at
// x_0 = 1 with bounds [2, 1].
TEST(ClaimsTest, BoundsThatCrossAreInfeasible) {
  const Eigen::Vector2d guess(0.5, 0.5);
  for (const Method& method : Methods()) {
    SCOPED_TRACE(method.name);
    auto solver = Solver::Create(std::make_unique<Boxed>(), method.config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    NlpStructure& s = solver->nlp<Boxed>().layout;
    s.x_lower[0] = 2.0;
    SolveResult result = solver->Solve(guess);
    EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible);
    EXPECT_EQ(result.message,
              "x[0]: the lower bound 2 is above the upper bound 1");
    s.x_lower[0] = 0.0;
    s.constraints[0].lower[0] = 5.0;
    result = solver->Solve(guess);
    EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible);
    EXPECT_EQ(result.message,
              "constraint sum, row 0: the lower bound 5 is above the upper "
              "bound 4");
    s.constraints[0].lower[0] = 0.0;
    s.x_lower[1] = kInfinity;
    result = solver->Solve(guess);
    EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible);
    EXPECT_EQ(result.message,
              "x[1]: no number lies between the bounds inf and inf");
    s.x_lower[1] = -kInfinity;
    result = solver->Solve(guess);
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_EQ(result.message, "");
  }
}

TEST(ClaimsTest, BrokenPromisesAreNamed) {
  const std::vector<std::pair<std::string, std::string>> mistakes = {
      {"residual", "residual pull, row 1 is nan at the guess"},
      {"objective", "the objective is inf at the guess"},
      {"row", "constraint sum, row 0 is nan at the guess"},
      {"gradient", "the derivative of the objective by x[1] is inf"},
      {"jacobian", "the derivative of constraint sum, row 0 by x[1] is nan"},
#ifdef NDEBUG  // An assertion stops the program otherwise.
      {"outside", "outside of its sparsity pattern"},
#endif
      {"hessian", "second derivative of the Lagrangian by x[1] and x[1] is"},
      {"bound", "x[0]: a bound is NaN"},
      {"pattern", "a sparsity pattern has changed"},
      {"more rows", "the number of constraints"},
      {"more residuals", "the number of residuals"},
      {"short bounds", "the number of variables or of their bounds"}};
  for (const Method& method : Methods()) {
    for (const auto& [mistake, message] : mistakes) {
      if (mistake == "hessian" &&
          !std::holds_alternative<ExactHessian>(method.config.curvature)) {
        continue;
      }
      SCOPED_TRACE(method.name + ", " + mistake);
      auto solver = Solver::Create(std::make_unique<Boxed>(), method.config);
      ASSERT_TRUE(solver.ok()) << solver.status();
      Boxed& problem = solver->nlp<Boxed>();
      problem.mistake = mistake;
      NlpStructure& s = problem.layout;
      if (mistake == "bound") s.x_upper[0] = std::nan("");
      if (mistake == "pattern") {
        std::swap(std::get<SparseLayout>(s.layout).jacobian.nonzeros[0],
                  std::get<SparseLayout>(s.layout).jacobian.nonzeros[1]);
      }
      if (mistake == "more rows") s.constraints.push_back(s.constraints[0]);
      if (mistake == "more residuals") ++s.residuals[0].size;
      if (mistake == "short bounds") s.x_lower.conservativeResize(1);
      const SolveResult result = solver->Solve(Eigen::Vector2d(0.5, 0.5));
      EXPECT_EQ(result.status, SolveStatus::kNumericalFailure);
      EXPECT_NE(result.message.find(message), std::string::npos)
          << result.message;
      // Zeros would read like a perfect answer.
      if (mistake != "hessian") {
        EXPECT_TRUE(std::isnan(result.objective));
        EXPECT_TRUE(std::isnan(result.residuals.primal));
        EXPECT_TRUE(std::isnan(result.residuals.dual));
        EXPECT_TRUE(std::isnan(result.residuals.complementarity));
      }
    }
  }
}

// A stage that breaks a promise later.
class Forgetful final : public Stage {
 public:
  explicit Forgetful(bool last) {
    layout.state = Euclidean(2);
    if (!last) layout.next_state = Euclidean(2);
    layout.num_controls = last ? 0 : 1;
    layout.u_lower = Eigen::VectorXd::Constant(layout.num_controls, -1.0);
    layout.u_upper = Eigen::VectorXd::Constant(layout.num_controls, 1.0);
    layout.residuals = {{.name = "size", .size = 2, .loss = {}}};
    layout.constraints = {{.name = "low",
                           .lower = Eigen::VectorXd::Constant(1, -kInfinity),
                           .upper = Eigen::VectorXd::Constant(1, 9.0),
                           .soft = {}}};
    layout.dynamics_jacobian = layout.constraint_jacobian =
        layout.residual_jacobian = DerivativeSource::kFiniteDifference;
    layout.dynamics_hessian = layout.constraint_hessian = layout.cost_hessian =
        DerivativeSource::kAnalytic;
  }
  const StageStructure& structure() const override { return layout; }
  void Residuals(const StagePoint& at, VectorRef r, MatrixRef*) override {
    r = at.x;
    if (mistake == "residual") r[1] = std::nan("");
  }
  double Cost(const StagePoint& at, VectorRef* gradient) override {
    const Index nu = at.u.size();
    if (gradient != nullptr) gradient->segment(2, nu) = at.u;
    return mistake == "cost" ? std::nan("") : 0.5 * at.u.squaredNorm();
  }
  void Dynamics(const StagePoint& at, VectorRef next, MatrixRef*) override {
    next[0] = at.x[0] + 0.1 * at.x[1];
    next[1] = at.x[1] + at.u[0];
    // Undefined next to the guess only.
    if (mistake == "derivative" && at.u[0] != 0.0) next[1] = std::nan("");
    if (mistake == "dynamics") next[1] = std::nan("");
  }
  void Constraints(const StagePoint& at, VectorRef c, MatrixRef*) override {
    c[0] = at.x[0];
    if (mistake == "constraint") c[0] = std::nan("");
  }
  void LagrangianHessian(const StagePoint& at, const StageMultipliers& w,
                         MatrixRef h) override {
    for (Index i = 0; i < at.u.size(); ++i) h(2 + i, 2 + i) = w.cost_scale;
  }
  std::unique_ptr<Stage> Clone() const override {
    return std::make_unique<Forgetful>(*this);
  }

  StageStructure layout;
  std::string mistake;
};

TEST(ClaimsTest, BrokenPromisesOfStagesAreNamed) {
  const std::vector<std::pair<std::string, std::string>> mistakes = {
      {"residual", "stage 2, residual size, row 1 is nan at the guess"},
      {"cost", "stage 2, the cost is nan at the guess"},
      {"dynamics", "stage 2, dynamics, row 1 is nan at the guess"},
      {"derivative",
       "the derivative of stage 2, dynamics, row 1 by stage 2, u[0] is nan"},
      {"constraint", "stage 2, constraint low, row 0 is nan at the guess"},
      {"crossing", "stage 2, u[0]: the lower bound 2 is above"},
      {"undefined bound", "stage 2, u[0]: a bound is NaN"},
      {"more bounds", "stage 2: the number of variables, rows or bounds"},
      {"more rows", "stage 2: the number of variables, rows or bounds"}};
  std::vector<Method> methods = Methods();
  methods.push_back({"Ddp", presets::Ddp()});
  for (const Method& method : methods) {
    for (const auto& [mistake, message] : mistakes) {
      SCOPED_TRACE(method.name + ", " + mistake);
      OcpProblem problem(Eigen::Vector2d(1.0, 0.0));
      problem.AddStages(Forgetful(false), 4);
      problem.AddStages(Forgetful(true), 1);
      const Trajectory guess = problem.MakeTrajectory();
      auto solver = Solver::Create(std::move(problem), method.config);
      ASSERT_TRUE(solver.ok()) << solver.status();
      ASSERT_EQ(solver->Solve(guess).status, SolveStatus::kConverged);
      Forgetful& stage = solver->stage<Forgetful>(2);
      stage.mistake = mistake;
      StageStructure& s = stage.layout;
      if (mistake == "crossing") s.u_lower[0] = 2.0;
      if (mistake == "undefined bound") s.u_lower[0] = std::nan("");
      if (mistake == "more bounds") s.u_lower.setZero(2);
      if (mistake == "more rows") s.constraints.push_back(s.constraints[0]);
      const SolveResult result = solver->Solve(guess);
      EXPECT_EQ(result.status, mistake == "crossing"
                                   ? SolveStatus::kLocallyInfeasible
                                   : SolveStatus::kNumericalFailure);
      EXPECT_NE(result.message.find(message), std::string::npos)
          << result.message;
    }
  }
}

// jacobian * [x, u, p] + offset.
class Linear final : public StageTerm {
 public:
  Linear(Eigen::MatrixXd jacobian, Eigen::VectorXd offset)
      : jacobian_(std::move(jacobian)), offset_(std::move(offset)) {}
  Index size() const override { return offset_.size(); }
  bool has_hessian() const override { return true; }  // Zero.
  void Evaluate(const StagePoint& at, const SharedValues&, VectorRef values,
                MatrixRef* jacobian) const override {
    Eigen::VectorXd z(jacobian_.cols());
    z << at.x, at.u, at.parameters;
    values = jacobian_ * z + offset_;
    if (jacobian != nullptr) jacobian->dense() = jacobian_;
  }

 private:
  Eigen::MatrixXd jacobian_;
  Eigen::VectorXd offset_;
};

enum class Flaw { kRedundantRows, kFixedVariables, kShiftedRows };

// A convex problem of 6 stages. Many of its constraints hold with equality at a
// feasible point, so that nothing may be strictly inside of all of them.
OcpProblem WithoutInterior(Flaw flaw, int seed) {
  // Not SeededRandom: the seeds are picked, and with others nothing may satisfy
  // the shifted rows.
  std::mt19937 rng(seed);
  const auto uniform = [&](double a, double b) {
    return UniformReal(a, b)(rng);
  };
  const auto integer = [&](int a, int b) { return UniformInt<int>(a, b)(rng); };
  const auto matrix = [&](Index rows, Index cols) {
    return Eigen::MatrixXd::NullaryExpr(rows, cols,
                                        [&] { return uniform(-1.0, 1.0); })
        .eval();
  };
  const bool parallel = flaw != Flaw::kFixedVariables;
  const Index np = seed % 3;
  const Eigen::VectorXd p = matrix(np, 1);
  constexpr int kStages = 6;
  Index nx[kStages], nu[kStages];
  for (int k = 0; k < kStages; ++k) {
    nx[k] = integer(1, 4);
    nu[k] = integer(0, 3);
  }
  Eigen::VectorXd x = matrix(nx[0], 1);
  OcpProblem problem(x);
  for (int k = 0; k < kStages; ++k) {
    const Eigen::VectorXd u = matrix(nu[k], 1);
    const Index n = nx[k] + nu[k] + np;
    Eigen::VectorXd z(n);
    z << x, u, p;
    StageBuilder stage(Euclidean(nx[k]), nu[k], np);
    Eigen::VectorXd next;
    if (k + 1 < kStages) {
      const Eigen::MatrixXd a = matrix(nx[k + 1], n);
      const Eigen::VectorXd b = matrix(nx[k + 1], 1);
      next = a * z + b;
      stage.SetDynamics(std::make_shared<Linear>(a, b), Euclidean(nx[k + 1]));
    }
    const Eigen::MatrixXd r = matrix(n, n);
    stage.AddResidual("residual", std::make_shared<Linear>(r, matrix(n, 1)));
    const Index m = integer(0, 3);
    Eigen::MatrixXd rows = matrix(m, n);
    if (parallel && m > 1) rows.row(1) = -2.0 * rows.row(0);
    if (parallel && m > 2) rows.row(2) = 0.5 * rows.row(0);
    for (Index i = 0; i < m; ++i) {
      double value = rows.row(i).dot(z);
      if (flaw == Flaw::kShiftedRows && uniform(0.0, 1.0) < 0.3) value += 0.2;
      const double kind = uniform(0.0, 1.0);
      double lower = value;
      if (kind > (parallel ? 0.6 : 0.2)) {
        lower -= 0.3 * rows.row(i).norm() * uniform(0.0, 1.0);
      }
      if (kind > 0.8) lower = -kInfinity;
      stage.AddConstraint(
          "row " + std::to_string(i),
          std::make_shared<Linear>(rows.row(i), Eigen::VectorXd::Zero(1)),
          {.lower = lower, .upper = value});
    }
    Eigen::VectorXd x_lower = x.array() - uniform(0.0, 1.0);
    Eigen::VectorXd x_upper = x.array() + uniform(0.0, 1.0);
    Eigen::VectorXd u_lower = u.array() - uniform(0.0, 1.0);
    Eigen::VectorXd u_upper = u.array() + uniform(0.0, 1.0);
    if (flaw == Flaw::kFixedVariables) {
      for (Index i = 0; i < nx[k]; ++i) {
        if (uniform(0.0, 1.0) < 0.3) x_lower[i] = x_upper[i] = x[i];
      }
      for (Index i = 0; i < nu[k]; ++i) {
        if (uniform(0.0, 1.0) < 0.4) u_lower[i] = u_upper[i] = u[i];
      }
    }
    for (Index i = 0; i < nx[k]; ++i) {
      if (uniform(0.0, 1.0) < 0.3) x_lower[i] = -kInfinity;
    }
    stage.SetStateBounds({x_lower, x_upper});
    stage.SetControlBounds({u_lower, u_upper});
    problem.AddStage(stage.Build());
    x = next;
  }
  return problem;
}

// The multipliers of an interior point method can grow without limit here, and
// the convergence test divides by their size. Without `dual_cap`, answers are
// up to 0.35% too high.
TEST(ClaimsTest, LargeMultipliersDoNotHideAWrongAnswer) {
  for (const auto& [flaw, seed] : {std::pair(Flaw::kRedundantRows, 124),
                                   std::pair(Flaw::kFixedVariables, 160),
                                   std::pair(Flaw::kShiftedRows, 415)}) {
    SCOPED_TRACE(seed);
    const auto solve = [&, flaw = flaw, seed = seed](SolverConfig config) {
      auto solver = Solver::Create(WithoutInterior(flaw, seed), config);
      EXPECT_TRUE(solver.ok()) << solver.status();
      return solver->Solve(solver->MakeTrajectory());
    };
    const SolveResult right = solve(presets::FilterSqp());
    ASSERT_EQ(right.status, SolveStatus::kConverged);
    const SolveResult result = solve(presets::InteriorPoint());
    if (result.status != SolveStatus::kConverged) continue;
    EXPECT_NEAR(result.objective, right.objective, 1e-4 * right.objective);
  }
}

TEST(ClaimsTest, LooseTolerancesAreNotCapped) {
  const KktResiduals dual{.primal = 0.0, .dual = 5e-3, .complementarity = 0.0};
  EXPECT_LE(RelativeError(dual, Tolerances{.dual = 1e-2}), 1.0);
  const KktResiduals products{
      .primal = 0.0, .dual = 0.0, .complementarity = 5e-3};
  EXPECT_LE(RelativeError(products, Tolerances{.complementarity = 1e-2}), 1.0);
}

// Riccati cannot resolve a tiny regularization of the relaxed rows. Restoration
// would then run until the iteration limit.
TEST(ClaimsTest, RestorationSoonSeesThatEquationsContradictEachOther) {
  for (const double slope : {-0.5, 0.5}) {
    SCOPED_TRACE(slope);
    OcpProblem problem(Eigen::Vector2d(0.3, -0.2));
    for (int k = 0; k < 5; ++k) {
      const Index nu = k < 4 ? 1 : 0;
      StageBuilder stage(Euclidean(2), nu);
      stage.AddResidual("size", std::make_shared<Linear>(
                                    Eigen::MatrixXd::Identity(2 + nu, 2 + nu),
                                    Eigen::VectorXd::Constant(2 + nu, 0.4)));
      if (k < 4) {
        Eigen::MatrixXd a(2, 3);
        a << 1.0, 0.5, 0.1, 0.0, 1.0, 0.5;
        stage.SetDynamics(std::make_shared<Linear>(a, Eigen::VectorXd::Zero(2)),
                          Euclidean(2));
        stage.SetControlBounds({-1.0, 1.0});
      }
      if (k == 2) {
        const Eigen::MatrixXd row = Eigen::RowVector3d(1.0, -0.5, 0.7);
        const Eigen::VectorXd zero = Eigen::VectorXd::Zero(1);
        stage.AddConstraint("a", std::make_shared<Linear>(row, zero),
                            Equal(0.1));
        stage.AddConstraint("b", std::make_shared<Linear>(slope * row, zero),
                            Equal(0.1 * slope + 0.2));
      }
      problem.AddStage(stage.Build());
    }
    SolverConfig config = presets::InteriorPoint();
    config.max_iterations = 1000;
    auto solver = Solver::Create(std::move(problem), config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    const SolveResult result = solver->Solve(solver->MakeTrajectory());
    EXPECT_EQ(result.status, SolveStatus::kLocallyInfeasible);
    EXPECT_LT(result.stats.iterations, 100);
  }
}

}  // namespace
}  // namespace slop
