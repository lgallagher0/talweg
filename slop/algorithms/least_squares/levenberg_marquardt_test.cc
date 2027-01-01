// Levenberg-Marquardt with and without constraints, and combined with
// penalties.

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "Eigen/Cholesky"
#include "Eigen/Dense"
#include "gtest/gtest.h"
#include "slop/core/random_test_util.h"
#include "slop/linalg/backends.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/nlp_builder.h"
#include "slop/problem/quadratic_test_util.h"
#include "slop/solver/config_test_util.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"
#include "slop/solver/trace_recorder.h"

namespace slop {
namespace {

struct Traced {
  SolveResult result;
  std::vector<TraceRecorder::Row> rows;
};

Trajectory At(const Eigen::VectorXd& x) { return Trajectory(x); }

Traced SolveTraced(std::unique_ptr<Nlp> problem, const SolverConfig& config,
                   const Trajectory& guess) {
  auto solver = Solver::Create(std::move(problem), config);
  EXPECT_TRUE(solver.ok()) << solver.status();
  if (!solver.ok()) return {};
  const auto trace = std::make_shared<TraceRecorder>();
  solver->AddObserver(trace);
  Traced traced{.result = solver->Solve(guess)};
  traced.rows = trace->rows();
  return traced;
}

SolverConfig LmWithPenalty(double rho) {
  SolverConfig config = presets::LevenbergMarquardt();
  config.equalities = AugmentedLagrangian{.initial_penalty = rho};
  config.inequalities = AugmentedLagrangian{.initial_penalty = rho};
  return config;
}

// The point of a circle nearest to (2, 0), found by walking around it from the
// far side.
std::unique_ptr<Nlp> AroundTheCircle() {
  NlpBuilder builder;
  const BlockId x = builder.AddVariables(2);
  builder.AddResidual("pull",
                      Autodiff(2,
                               [](auto&& x, auto&& out) {
                                 out[0] = x[0] - 2.0;
                                 out[1] = x[1];
                               }),
                      LeastSquares{}, {x});
  builder.AddConstraint(
      "circle",
      Autodiff(1, [](auto&& x, auto&& out) { out[0] = x.squaredNorm(); }),
      Equal(1.0), {x});
  return builder.Build();
}

// Damping leaves out the constraint, but that alone would not be enough: a full
// step along the circle leaves it, at a cost of rho times the fourth power of
// its size. Without a correction for that, a high rho allows only tiny steps.
TEST(LevenbergMarquardtTest, HighPenaltiesDoNotChokeMovementAlongConstraints) {
  for (double rho : {1e2, 1e4, 1e6, 1e8}) {
    SCOPED_TRACE(rho);
    const Traced traced = SolveTraced(AroundTheCircle(), LmWithPenalty(rho),
                                      At(Eigen::Vector2d(-0.8, 0.6)));
    EXPECT_EQ(traced.result.status, SolveStatus::kConverged);
    EXPECT_NEAR(traced.result.solution.x[0], 1.0, 1e-5);
    EXPECT_LE(traced.result.stats.iterations, 50);
  }
}

// At a moderate rho every step is good enough to accept, but poor, so the
// damping stays where steps are short. Correcting only rejected steps takes
// more iterations than the limit here.
TEST(LevenbergMarquardtTest, PoorAcceptedStepsAreCorrectedToo) {
  const Traced traced = SolveTraced(AroundTheCircle(), LmWithPenalty(1e2),
                                    At(Eigen::Vector2d(-0.8, 0.6)));
  EXPECT_EQ(traced.result.status, SolveStatus::kConverged);
  EXPECT_LE(traced.result.stats.iterations, 23);
}

// The condensed form squares rho's effect on the condition number.
TEST(LevenbergMarquardtTest, PrimalDualFormIsAccurateAtHighPenalties) {
  constexpr Index n = 8, m = 3;
  std::mt19937 random = SeededRandom(1);
  Normal normal;
  Eigen::MatrixXd root(n, n), jacobian(m, n);
  for (double& v : root.reshaped()) v = normal(random);
  for (double& v : jacobian.reshaped()) v = normal(random);
  const Eigen::MatrixXd hessian =
      root * root.transpose() + Eigen::MatrixXd::Identity(n, n);
  Eigen::VectorXd dx(n), y(m);
  for (double& v : dx) v = normal(random);
  for (double& v : y) v = normal(random);

  StoredMatrix h = StoredMatrix::Dense(n, n, /*symmetric=*/true);
  StoredMatrix j = StoredMatrix::Dense(m, n);
  h.ref().dense() = hessian;
  j.ref().dense() = jacobian;
  KktSystem system;
  system.hessian = &h;
  system.jacobian = &j;
  system.Reset();
  const auto solver = *MakeLdl(LdlBackend::kDense);
  ASSERT_TRUE(solver->Analyze(system).ok());
  for (double rho : {1e2, 1e4, 1e6, 1e8, 1e10, 1e12}) {
    SCOPED_TRACE(rho);
    // dx and y solve this exactly, up to roundoff in the right side.
    Eigen::VectorXd rhs(n + m);
    rhs << hessian * dx + jacobian.transpose() * y, jacobian * dx - y / rho;
    system.d.setConstant(1.0 / rho);
    system.kinds.assign(m, RowKind::kRegularized);
    ASSERT_EQ(solver->Factor(system).status, FactorStatus::kOk);
    Eigen::VectorXd full(n + m);
    solver->Solve(rhs, full);
    const double full_error =
        std::max((full.head(n) - dx).lpNorm<Eigen::Infinity>(),
                 (full.tail(m) - y).lpNorm<Eigen::Infinity>());

    const Eigen::MatrixXd folded =
        hessian + rho * jacobian.transpose() * jacobian;
    const Eigen::VectorXd condensed = folded.llt().solve(
        rhs.head(n) + rho * jacobian.transpose() * rhs.tail(m));
    const Eigen::VectorXd condensed_y =
        rho * (jacobian * condensed - rhs.tail(m));
    const double condensed_error =
        std::max((condensed - dx).lpNorm<Eigen::Infinity>(),
                 (condensed_y - y).lpNorm<Eigen::Infinity>());
    EXPECT_LT(full_error, 1e-12);
    if (rho >= 1e8) {
      EXPECT_GT(condensed_error, 1e3 * full_error);
    }
  }
}

// Many constraints meet at the solution and most of their multipliers are zero,
// so the active set can change at every step there.
TEST(LevenbergMarquardtTest, ActiveSetsDoNotCycle) {
  int most = 0, num_there = 0;
  for (unsigned seed = 0; seed < 50; ++seed) {
    SCOPED_TRACE(seed);
    constexpr Index n = 5, m = 30;
    std::mt19937 random = SeededRandom(seed);
    Normal normal;
    Eigen::MatrixXd a(m, n);
    for (double& v : a.reshaped()) v = normal(random);
    // All rows are active at 0. The first two hold it with real multipliers,
    // the third with a tiny one.
    const Eigen::VectorXd target = a.row(0).transpose() +
                                   0.5 * a.row(1).transpose() +
                                   1e-7 * a.row(2).transpose();
    NlpBuilder builder;
    const BlockId x = builder.AddVariables(n);
    builder.AddResidual("near",
                        Autodiff(n,
                                 [target](auto&& x, auto&& out) {
                                   for (Index i = 0; i < n; ++i) {
                                     out[i] = x[i] - target[i];
                                   }
                                 }),
                        LeastSquares{}, {x});
    builder.AddConstraint("cone",
                          Autodiff(m,
                                   [a](auto&& x, auto&& out) {
                                     for (Index i = 0; i < m; ++i) {
                                       out[i] = 0.1 * x[0] * x[1];
                                       for (Index c = 0; c < n; ++c) {
                                         out[i] += a(i, c) * x[c];
                                       }
                                     }
                                   }),
                          {.upper = 0.0}, {x});
    std::unique_ptr<Nlp> problem = builder.Build();
    for (const SolverConfig& config :
         {presets::LevenbergMarquardt(), presets::ProximalAl()}) {
      const Traced traced = SolveTraced(problem->Clone(), config,
                                        At(Eigen::VectorXd::Constant(n, 1.0)));
      EXPECT_EQ(traced.result.status, SolveStatus::kConverged);
      // The rows are not convex. Now and then, a solve ends at another solution
      // far away, which takes longer and has no such corner.
      if (traced.result.solution.x.norm() > 1e-3) continue;
      ++num_there;
      most = std::max(most, traced.result.stats.iterations);
    }
  }
  EXPECT_LE(most, 15);
  EXPECT_GE(num_there, 80);
}

// y = 2 + 3 t with three wild points.
std::unique_ptr<Nlp> Line(const Loss& loss, bool constrained) {
  NlpBuilder builder;
  const BlockId x = builder.AddVariables(2);
  for (int i = 0; i < 20; ++i) {
    const double t = 0.1 * i;
    const double y = 2.0 + 3.0 * t + (i % 7 == 3 ? 40.0 : 0.0);
    builder.AddResidual(
        "point " + std::to_string(i),
        Autodiff(
            1, [t, y](auto&& x, auto&& out) { out[0] = x[0] + x[1] * t - y; }),
        loss, {x});
  }
  if (constrained) {
    builder.AddConstraint(
        "steep",
        Autodiff(1, [](auto&& x, auto&& out) { out[0] = x[1] * x[1]; }),
        {.lower = 16.0}, {x});
  }
  return builder.Build();
}

TEST(LevenbergMarquardtTest, RobustLossesIgnoreOutliers) {
  const Trajectory guess(Eigen::VectorXd(Eigen::Vector2d(0.0, 1.0)));
  const std::vector<std::pair<Loss, double>> losses = {
      {LeastSquares{}, -1.0},
      {Huber{.delta = 0.1}, 0.1},
      {Cauchy{.delta = 0.1}, 0.01}};
  for (const auto& [loss, error] : losses) {
    SCOPED_TRACE(loss.index());
    const Traced free =
        SolveTraced(Line(loss, false), presets::LevenbergMarquardt(), guess);
    EXPECT_EQ(free.result.status, SolveStatus::kConverged);
    const double miss =
        (free.result.solution.x - Eigen::Vector2d(2.0, 3.0)).norm();
    if (error > 0.0) {
      EXPECT_LT(miss, error);
    } else {
      EXPECT_GT(miss, 1.0);
    }
    // The loss must not touch the constraint: a slope of at least 4.
    const Traced held =
        SolveTraced(Line(loss, true), presets::LevenbergMarquardt(), guess);
    EXPECT_EQ(held.result.status, SolveStatus::kConverged);
    EXPECT_GE(held.result.solution.x[1], 4.0 - 1e-5);
  }
}

// A location between outliers on both sides. Each is just beyond the bend of
// the loss, where it has no curvature, but the model believes in nearly as much
// as an inlier has. So a step goes a tenth of the way.
TEST(LevenbergMarquardtTest, OutliersDoNotSlowDownTheEnd) {
  NlpBuilder builder;
  const BlockId x = builder.AddVariables(1);
  const auto add = [&](double at) {
    builder.AddResidual(
        "datum",
        Autodiff(1, [at](auto&& x, auto&& out) { out[0] = x[0] - at; }),
        Huber{.delta = 1.0}, {x});
  };
  add(0.1);
  for (int k = 0; k < 5; ++k) {
    add(1.3);
    add(-1.3);
  }
  const SolveResult result =
      SolveTraced(builder.Build(), presets::LevenbergMarquardt(),
                  At(Eigen::VectorXd::Constant(1, -0.1)))
          .result;
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.x[0], 0.1, 1e-6);
  EXPECT_LT(result.stats.iterations, 20);
}

// The machinery for constraints does nothing without them.
TEST(LevenbergMarquardtTest, ConstraintsCostNothingWhenAbsent) {
  const Trajectory guess(Eigen::VectorXd(Eigen::Vector2d(0.0, 1.0)));
  const SolveResult plain = SolveTraced(Line(Huber{.delta = 0.1}, false),
                                        presets::LevenbergMarquardt(), guess)
                                .result;
  const SolveResult with = SolveTraced(Line(Huber{.delta = 0.1}, false),
                                       presets::LevenbergMarquardt(), guess)
                               .result;
  EXPECT_EQ(plain.solution.x, with.solution.x);
  EXPECT_EQ(plain.stats.iterations, with.stats.iterations);
  EXPECT_EQ(plain.stats.factorizations, with.stats.factorizations);
  EXPECT_EQ(plain.stats.linear_solves, with.stats.linear_solves);
}

TEST(LevenbergMarquardtTest, InfeasibleProblemsEnd) {
  // x^2 + 1 = 0 is violated least at 0.
  NlpBuilder builder;
  const BlockId x = builder.AddVariables(1);
  builder.AddResidual(
      "near", Autodiff(1, [](auto&& x, auto&& out) { out[0] = x[0] - 1.0; }),
      LeastSquares{}, {x});
  builder.AddConstraint(
      "impossible",
      Autodiff(1, [](auto&& x, auto&& out) { out[0] = x[0] * x[0] + 1.0; }),
      Equal(0.0), {x});
  std::unique_ptr<Nlp> problem = builder.Build();
  for (const SolverConfig& config :
       {presets::LevenbergMarquardt(), presets::ProximalAl()}) {
    const Traced traced = SolveTraced(problem->Clone(), config,
                                      At(Eigen::VectorXd::Constant(1, 2.0)));
    EXPECT_EQ(traced.result.status, SolveStatus::kLocallyInfeasible);
    EXPECT_NEAR(traced.result.solution.x[0], 0.0, 1e-3);
    double largest = 0.0;
    for (const auto& row : traced.rows) {
      largest = std::max(largest, row.view.rho);
    }
    EXPECT_LE(largest, AugmentedLagrangian{}.max_penalty);
  }
}

// The multiplier is 1/2 at the solution, so along the circle the Lagrangian
// has curvature 1 + 2 * 1/2 = 2, while Gauss-Newton sees 1. Its full step from
// a distance y ends at -y, just as far away. A cold solve has learned a damping
// near 1 by the time it gets close. A warm start has to learn it there, which
// can take more iterations than a cold solve, although its multipliers are
// right. With the circle's curvature, it is fast.
TEST(LevenbergMarquardtTest, WarmStartsKeepMultipliers) {
  SolverConfig curved = presets::LevenbergMarquardt();
  curved.curvature = ExactHessian{.residuals = false};
  for (const SolverConfig& config :
       {presets::LevenbergMarquardt(), curved, presets::ProximalAl()}) {
    const Traced cold =
        SolveTraced(AroundTheCircle(), config, At(Eigen::Vector2d(0.0, 1.0)));
    ASSERT_EQ(cold.result.status, SolveStatus::kConverged);
    const Traced warm =
        SolveTraced(AroundTheCircle(), config, cold.result.solution);
    EXPECT_EQ(warm.result.status, SolveStatus::kConverged);
    EXPECT_LE(warm.result.stats.iterations, 1);
    // Close to a solution, as in MPC.
    Trajectory near = cold.result.solution;
    near.x[1] += 1e-2;
    const Traced close = SolveTraced(AroundTheCircle(), config, near);
    EXPECT_EQ(close.result.status, SolveStatus::kConverged);
    ASSERT_FALSE(close.rows.empty());
    // Penalties only ever rise, so they are not handed on.
    EXPECT_LE(close.rows[0].view.rho, cold.rows.back().view.rho);
    if (std::holds_alternative<GaussNewton>(config.curvature)) {
      ASSERT_GT(close.rows.size(), 2);
      EXPECT_NEAR(close.rows[1].view.step_size, 2e-2, 1e-3);  // To -y.
      EXPECT_NEAR(close.rows[1].view.residuals.dual,
                  close.rows[0].view.residuals.dual, 1e-3);
    } else {
      EXPECT_LT(2 * close.result.stats.iterations,
                cold.result.stats.iterations);
    }
  }
}

// Restarts choose penalties this way. A barrier sets multipliers of its own
// before, which must not count.
TEST(LevenbergMarquardtTest, AGuessWithoutMultipliersChoosesPenalties) {
  NlpBuilder builder;
  const BlockId x = builder.AddVariables(2, {.lower = 0.0});
  builder.AddResidual("near",
                      Autodiff(2,
                               [](auto&& x, auto&& out) {
                                 out[0] = x[0] - 1.0;
                                 out[1] = x[1] - 1.0;
                               }),
                      LeastSquares{}, {x});
  builder.AddConstraint(
      "sum", Autodiff(1, [](auto&& x, auto&& out) { out[0] = x[0] + x[1]; }),
      Equal(1.0), {x});
  std::unique_ptr<Nlp> problem = builder.Build();
  for (const SolverConfig& config :
       {PenalizedInteriorPoint(), presets::ProximalAl()}) {
    Trajectory guess = At(Eigen::Vector2d(1.0, 1.0));
    guess.lambda.setZero(1);
    guess.penalties.setConstant(1, 3e3);
    const Traced given = SolveTraced(problem->Clone(), config, guess);
    EXPECT_EQ(given.result.status, SolveStatus::kConverged);
    ASSERT_FALSE(given.rows.empty());
    EXPECT_NEAR(given.rows[0].view.rho, 3e3, 1e-6);
  }
}

// The slack of a barrier starts away from its row. With more damping, it only
// moves there, across its bound.
TEST(LevenbergMarquardtTest, ShortensStepsWhereDampingCannot) {
  SolverConfig config = presets::LevenbergMarquardt();
  config.equalities = Exact{};
  config.inequalities = Barrier{};
  auto problem = std::make_unique<QuadraticNlp>(1);
  problem->Q(0, 0) = 1.0;
  problem->q[0] = -2.0;
  problem->AddRow(Eigen::VectorXd::Constant(1, 0.25), 0.0, -kInfinity, -0.6);
  const Traced traced = SolveTraced(std::move(problem), config,
                                    At(Eigen::VectorXd::Constant(1, -0.8)));
  EXPECT_EQ(traced.result.status, SolveStatus::kConverged);
  EXPECT_NEAR(traced.result.solution.x[0], -2.4, 1e-4);
}

}  // namespace
}  // namespace slop
