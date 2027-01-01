// A solver that has been through anything must solve the next problem exactly
// as a new one does.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"
#include "slop/core/random_test_util.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/stage.h"
#include "slop/solver/config_test_util.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace slop {
namespace {

// What may change between solves.
struct Numbers {
  double gravity = 5.0;
  double target = 0.0;
  double torque = 4.0;     // Bounds of u[0] are -+ this.
  double speed = 3.0;      // Bounds of x[1].
  double row_upper = 4.0;  // x[1] + 0.3 u[0] + 0.1 x[0]^2 lies below.
  double link = 0.0;       // u[0] + 2 u[1] + 0.2 x[0]^2 is this,
  double slack = 0.0;      // or up to this much larger.
  // Calls of Dynamics from which on it is undefined, or throws.
  int undefined_after = std::numeric_limits<int>::max();
  int throws_after = std::numeric_limits<int>::max();
};

struct Shape {
  bool bounds = true;
  bool rows = true;  // An inequality and an equality in every running stage.
  bool terminal = false;  // The last state has to reach its target.
  Index parameters = 0;
  bool slow = false;  // Slow enough to wake other threads.
  bool soft = false;  // The inequality has a quadratic penalty.
};

class TunableStage final : public Stage {
 public:
  TunableStage(const Shape& shape, bool last, const Numbers& numbers)
      : shape_(shape), last_(last) {
    structure_.state = Euclidean(2);
    structure_.num_parameters = shape.parameters;
    if (!last) {
      structure_.next_state = Euclidean(2);
      structure_.num_controls = 2;
    }
    structure_.residuals = {{.name = "all", .size = last ? 2 : 4, .loss = {}}};
    if (!last && shape.rows) {
      structure_.constraints = {
          {.name = "below",
           .lower = One(-kInfinity),
           .upper = One(0.0),
           .soft = {}},
          {.name = "link", .lower = One(0.0), .upper = One(0.0), .soft = {}}};
    }
    if (last && shape.terminal) {
      structure_.constraints = {
          {.name = "end", .lower = One(0.0), .upper = One(0.0), .soft = {}}};
    }
    if (!last && shape.rows && shape.soft) {
      // Hard and soft rows cannot share a name.
      structure_.constraints[0].name = "softly below";
      structure_.constraints[0].soft = L2Penalty{.weight = 10.0};
    }
    structure_.cost_hessian = DerivativeSource::kAnalytic;
    structure_.dynamics_hessian = DerivativeSource::kAnalytic;
    structure_.constraint_hessian = DerivativeSource::kAnalytic;
    set(numbers);
  }

  void set(const Numbers& numbers) {
    numbers_ = numbers;
    calls_ = 0;
    if (shape_.bounds) {
      structure_.x_lower = Eigen::Vector2d(-kInfinity, -numbers.speed);
      structure_.x_upper = Eigen::Vector2d(kInfinity, numbers.speed);
      if (!last_) {
        structure_.u_lower = Eigen::Vector2d(-numbers.torque, -kInfinity);
        structure_.u_upper = Eigen::Vector2d(numbers.torque, kInfinity);
      }
    }
    if (!last_ && shape_.rows) {
      structure_.constraints[0].upper[0] = numbers.row_upper;
      structure_.constraints[1].lower[0] = numbers.link;
      structure_.constraints[1].upper[0] = numbers.link + numbers.slack;
    }
    if (last_ && shape_.terminal) {
      structure_.constraints[0].lower[0] = numbers.target;
      structure_.constraints[0].upper[0] = numbers.target;
    }
  }

  const StageStructure& structure() const override { return structure_; }

  void Residuals(const StagePoint& at, VectorRef r, MatrixRef* j) override {
    r[0] = 2.0 * (at.x[0] - numbers_.target);
    r[1] = 0.3 * at.x[1];
    if (j != nullptr) {
      (*j)(0, 0) = 2.0;
      (*j)(1, 1) = 0.3;
    }
    if (last_) return;
    for (int i = 0; i < 2; ++i) {
      r[2 + i] = 0.2 * at.u[i];
      if (j != nullptr) (*j)(2 + i, 2 + i) = 0.2;
    }
  }

  double Cost(const StagePoint& at, VectorRef* gradient) override {
    if (shape_.parameters == 0) return 0.0;
    const double p = at.parameters[0];
    if (gradient != nullptr) (*gradient)[last_ ? 2 : 4] = 0.1 * p;
    return 0.05 * p * p;
  }

  void Dynamics(const StagePoint& at, VectorRef next, MatrixRef* j) override {
    ++calls_;
    if (shape_.slow) {
      const auto end =
          std::chrono::steady_clock::now() + std::chrono::microseconds(30);
      while (std::chrono::steady_clock::now() < end) {
      }
    }
    if (calls_ > numbers_.throws_after) throw std::runtime_error("broken");
    const double p = shape_.parameters > 0 ? at.parameters[0] : 0.0;
    next[1] = at.x[1] + kStep * (at.u[0] - 0.5 * at.u[1] + p -
                                 numbers_.gravity * std::sin(at.x[0]));
    next[0] = at.x[0] + kStep * at.x[1];
    if (calls_ > numbers_.undefined_after) next[0] = std::nan("");
    if (j == nullptr) return;
    (*j)(0, 0) = 1.0;
    (*j)(0, 1) = kStep;
    (*j)(1, 0) = -kStep * numbers_.gravity * std::cos(at.x[0]);
    (*j)(1, 1) = 1.0;
    (*j)(1, 2) = kStep;
    (*j)(1, 3) = -0.5 * kStep;
    if (shape_.parameters > 0) (*j)(1, 4) = kStep;
  }

  void Constraints(const StagePoint& at, VectorRef c, MatrixRef* j) override {
    if (last_) {
      if (!shape_.terminal) return;
      c[0] = at.x[0];
      if (j != nullptr) (*j)(0, 0) = 1.0;
      return;
    }
    if (!shape_.rows) return;
    c[0] = at.x[1] + 0.3 * at.u[0] + 0.1 * at.x[0] * at.x[0];
    c[1] = at.u[0] + 2.0 * at.u[1] + 0.2 * at.x[0] * at.x[0];
    if (j == nullptr) return;
    (*j)(0, 0) = 0.2 * at.x[0];
    (*j)(0, 1) = 1.0;
    (*j)(0, 2) = 0.3;
    (*j)(1, 0) = 0.4 * at.x[0];
    (*j)(1, 2) = 1.0;
    (*j)(1, 3) = 2.0;
  }

  void LagrangianHessian(const StagePoint& at, const StageMultipliers& weights,
                         MatrixRef hessian) override {
    double sum = 0.0;
    if (weights.dynamics.size() > 0) {
      sum += weights.dynamics[1] * kStep * numbers_.gravity * std::sin(at.x[0]);
    }
    if (!last_ && weights.constraints.size() > 0) {
      sum += 0.2 * weights.constraints[0] + 0.4 * weights.constraints[1];
    }
    hessian(0, 0) = sum;
    if (shape_.parameters > 0) {
      const Index p = last_ ? 2 : 4;
      hessian(p, p) = 0.1 * weights.cost_scale;
    }
  }

  std::unique_ptr<Stage> Clone() const override {
    return std::make_unique<TunableStage>(*this);
  }

 private:
  static constexpr double kStep = 0.1;
  static Eigen::VectorXd One(double value) {
    return Eigen::VectorXd::Constant(1, value);
  }

  Shape shape_;
  bool last_;
  Numbers numbers_;
  StageStructure structure_;
  int calls_ = 0;
};

struct Instance {
  Eigen::Vector2d start = Eigen::Vector2d::Zero();
  std::vector<Numbers> stages;
};

OcpProblem Build(const Shape& shape, const Instance& instance) {
  OcpProblem problem(instance.start);
  for (size_t k = 0; k < instance.stages.size(); ++k) {
    problem.AddStage(std::make_unique<TunableStage>(
        shape, k + 1 == instance.stages.size(), instance.stages[k]));
  }
  if (shape.parameters > 0) {
    problem.SetParameterBounds({.lower = -kInfinity, .upper = kInfinity});
  }
  return problem;
}

Instance Draw(int num_stages, std::mt19937& random) {
  const auto uniform = [&](double low, double high) {
    return UniformReal(low, high)(random);
  };
  Instance instance;
  instance.start = Eigen::Vector2d(uniform(-1.5, 1.5), uniform(-1.0, 1.0));
  Numbers all;
  all.gravity = uniform(-6.0, 6.0);
  all.target = uniform(-0.6, 0.6);
  // Some problems have no solution.
  all.torque = uniform(0.5, 6.0);
  all.speed = uniform(0.6, 4.0);
  all.row_upper = uniform(0.5, 4.0);
  for (int k = 0; k < num_stages; ++k) {
    Numbers n = all;
    n.torque *= uniform(0.8, 1.2);
    n.link = uniform(-0.5, 0.5);
    instance.stages.push_back(n);
  }
  return instance;
}

struct Case {
  std::string name;
  SolverConfig config;
  Shape shape;
};

SolverConfig With(SolverConfig config, int threads) {
  config.threads = threads;
  return config;
}

SolverConfig RollingOut(SolverConfig config) {
  config.step = NonlinearRollout{};
  config.acceptance = MeritFunction{};
  config.relaxation = NoRelaxation{};
  return config;
}

SolverConfig Damped(SolverConfig config) {
  config.mechanism = LevenbergMarquardt{};
  return config;
}

SolverConfig Learning(SolverConfig config, const Curvature& curvature) {
  config.curvature = curvature;
  // Riccati cannot use a matrix that mixes stages.
  if (std::holds_alternative<LBfgs>(curvature)) config.subproblem = Ldl{};
  return config;
}

SolverConfig Ilqr() {
  SolverConfig config = presets::Ddp();
  config.curvature = GaussNewton{};
  config.equalities = Exact{};
  return config;
}

SolverConfig Fddp() {
  SolverConfig config = presets::Ddp();
  config.step = NonlinearRollout{.close_gaps_gradually = true};
  return config;
}

SolverConfig BoxControls() {
  SolverConfig config = presets::Ddp();
  config.step = NonlinearRollout{.box_controls = true};
  return config;
}

std::vector<Case> Cases() {
  const Shape full;
  const Shape terminal{.terminal = true};
  const Shape free{.bounds = false, .rows = false};
  const Shape shared{.parameters = 1};
  return {
      {"InteriorPoint", presets::InteriorPoint(), full},
      {"InteriorPointTerminal", presets::InteriorPoint(), terminal},
      {"InteriorPointParameters", presets::InteriorPoint(), shared},
      {"InteriorPointThreads", With(presets::InteriorPoint(), 4), terminal},
      {"DdpThreads", With(presets::Ddp(), 4), full},
      {"PenalizedInteriorPoint", PenalizedInteriorPoint(), terminal},
      {"ProximalAl", presets::ProximalAl(), full},
      {"LevenbergMarquardt", presets::LevenbergMarquardt(), full},
      {"ProximalAlParameters", presets::ProximalAl(), shared},
      {"FilterSqp", presets::FilterSqp(), full},
      {"FunnelSqp", presets::FunnelSqp(), terminal},
      {"Slp", presets::Slp(), terminal},
      {"Slqp", presets::Slqp(), terminal},
      {"Ddp", presets::Ddp(), full},
      {"DdpBoxControls", BoxControls(), full},
      {"DdpTerminal", presets::Ddp(), terminal},
      {"Ilqr", Ilqr(), free},
      {"IlqrDamped", Damped(Ilqr()), free},
      {"Fddp", Fddp(), free},
      {"FddpDamped", Damped(Fddp()), free},
      {"QuasiNewton", Learning(presets::InteriorPoint(), QuasiNewton{}), full},
      {"LBfgs", Learning(presets::InteriorPoint(), LBfgs{}), shared},
      {"BarrierRollout", RollingOut(presets::InteriorPoint()), full},
      {"BarrierRolloutTerminal", RollingOut(presets::InteriorPoint()),
       terminal},
  };
}

// Both are NaN if a solve fails at its start.
void ExpectSame(double a, double b) {
  EXPECT_TRUE(a == b || (std::isnan(a) && std::isnan(b))) << a << " and " << b;
}

void ExpectSame(const SolveResult& a, const SolveResult& b) {
  EXPECT_STREQ(ToString(a.status), ToString(b.status));
  EXPECT_EQ(a.stats.iterations, b.stats.iterations);
  EXPECT_EQ(a.stats.factorizations, b.stats.factorizations);
  EXPECT_EQ(a.stats.linear_solves, b.stats.linear_solves);
  EXPECT_EQ(a.stats.evaluations.constraints, b.stats.evaluations.constraints);
  ExpectSame(a.objective, b.objective);
  ExpectSame(a.residuals.primal, b.residuals.primal);
  ExpectSame(a.residuals.dual, b.residuals.dual);
  EXPECT_TRUE(a.solution.x == b.solution.x)
      << (a.solution.x - b.solution.x).norm();
  EXPECT_TRUE(a.solution.lambda == b.solution.lambda)
      << (a.solution.lambda - b.solution.lambda).norm();
  EXPECT_TRUE(a.solution.z == b.solution.z)
      << (a.solution.z - b.solution.z).norm();
  EXPECT_TRUE(a.solution.penalties == b.solution.penalties);
  EXPECT_EQ(a.solution.barrier, b.solution.barrier);
  ASSERT_EQ(a.gains.size(), b.gains.size());
  for (size_t k = 0; k < a.gains.size(); ++k) {
    EXPECT_TRUE(a.gains[k] == b.gains[k]) << "stage " << k << "\n"
                                          << a.gains[k] << "\nand\n"
                                          << b.gains[k];
  }
}

// The optimality conditions, written out by hand. The solver has no part in it.
void ExpectOptimal(const Shape& shape, const Instance& instance,
                   const SolveResult& result) {
  constexpr double kStep = 0.1;
  const Trajectory& at = result.solution;
  const Index last = at.num_stages() - 1;
  const double size = 1.0 + at.lambda.lpNorm<Eigen::Infinity>() +
                      at.z.lpNorm<Eigen::Infinity>();
  const double p = shape.parameters > 0 ? at.parameters()[0] : 0.0;
  double primal = (at.state(0) - instance.start).lpNorm<Eigen::Infinity>();
  double dual = 0.0;
  double products = 0.0;
  double dp = 0.0;
  const auto bound = [&](double value, double lower, double upper, double z) {
    primal = std::max({primal, lower - value, value - upper});
    // A positive multiplier belongs to the upper bound.
    const double room = z > 0.0 ? upper - value : value - lower;
    if (std::isinf(room)) {
      dual = std::max(dual, std::abs(z));
    } else {
      products = std::max(products, std::abs(z * room));
    }
  };
  for (Index k = 0; k <= last; ++k) {
    const Numbers& n = instance.stages[k];
    const Eigen::Vector2d x = at.state(k);
    Eigen::Vector2d dx(4.0 * (x[0] - n.target), 0.09 * x[1]);
    dx += at.state_bound_multipliers(k);
    if (k > 0) dx -= at.dynamics_multipliers(k - 1);
    if (shape.parameters > 0) dp += 0.1 * p;
    if (shape.bounds && k > 0) {  // They do not apply to a given state.
      bound(x[1], -n.speed, n.speed, at.state_bound_multipliers(k)[1]);
    }
    if (k == last) {
      if (shape.terminal) {
        primal = std::max(primal, std::abs(x[0] - n.target));
        dx[0] += at.constraint_multipliers(k)[0];
      }
      dual = std::max(dual, dx.lpNorm<Eigen::Infinity>());
      break;
    }
    const Eigen::Vector2d u = at.control(k);
    const Eigen::Vector2d y = at.dynamics_multipliers(k);
    Eigen::Vector2d du = 0.04 * u;
    du += at.control_bound_multipliers(k);
    if (shape.bounds) {
      bound(u[0], -n.torque, n.torque, at.control_bound_multipliers(k)[0]);
    }
    const Eigen::Vector2d next(
        x[0] + kStep * x[1],
        x[1] + kStep * (u[0] - 0.5 * u[1] + p - n.gravity * std::sin(x[0])));
    primal =
        std::max(primal, (next - at.state(k + 1)).lpNorm<Eigen::Infinity>());
    dx[0] += y[0] - kStep * n.gravity * std::cos(x[0]) * y[1];
    dx[1] += kStep * y[0] + y[1];
    du[0] += kStep * y[1];
    du[1] -= 0.5 * kStep * y[1];
    dp += kStep * y[1];
    if (shape.rows) {
      const Eigen::Vector2d c = at.constraint_multipliers(k);
      bound(x[1] + 0.3 * u[0] + 0.1 * x[0] * x[0], -kInfinity, n.row_upper,
            c[0]);
      bound(u[0] + 2.0 * u[1] + 0.2 * x[0] * x[0], n.link, n.link + n.slack,
            c[1]);
      dx[0] += 0.2 * x[0] * c[0] + 0.4 * x[0] * c[1];
      dx[1] += c[0];
      du[0] += 0.3 * c[0] + c[1];
      du[1] += 2.0 * c[1];
    }
    // The multipliers of the initial state make up for the rest of x_0.
    if (k > 0) dual = std::max(dual, dx.lpNorm<Eigen::Infinity>());
    dual = std::max(dual, du.lpNorm<Eigen::Infinity>());
  }
  if (shape.parameters > 0) dual = std::max(dual, std::abs(dp));
  EXPECT_LE(primal, 2e-6);
  EXPECT_LT(dual, 1e-5 * size);
  EXPECT_LT(products, 1e-5 * size);
}

class ReuseTest : public testing::TestWithParam<Case> {};

TEST_P(ReuseTest, SolvesLikeANewSolver) {
  constexpr int kStages = 9;
  const auto& [name, config, shape] = GetParam();
  int converged = 0, others = 0, thrown = 0;
  for (int series = 0; series < 12; ++series) {
    std::mt19937 random = SeededRandom(100 + series);
    const auto chance = [&](double p) { return UniformReal()(random) < p; };
    Instance instance = Draw(kStages, random);
    auto solver = Solver::Create(Build(shape, instance), config);
    ASSERT_TRUE(solver.ok()) << solver.status();
    SolveResult last;
    last.solution = Build(shape, instance).MakeTrajectory();
    for (int pass = 0; pass < 12; ++pass) {
      SCOPED_TRACE(name + " series " + std::to_string(series) + " pass " +
                   std::to_string(pass));
      if (pass > 0 && chance(0.4)) {
        // Of the same structure, so that the solver keeps everything.
        ASSERT_TRUE(solver->ShiftHorizon().ok());
        instance.stages.erase(instance.stages.begin());
        instance.stages.insert(instance.stages.end() - 1,
                               instance.stages[kStages - 3]);
        last.solution.ShiftHorizon();
      }
      if (chance(0.7)) {
        const Instance next = Draw(kStages, random);
        if (chance(0.5)) instance.stages = next.stages;
        instance.start = next.start;
        if (chance(0.2)) {
          instance.stages[4].undefined_after = UniformInt(1, 12)(random);
        } else if (chance(0.2)) {
          instance.stages[5].throws_after = UniformInt(1, 12)(random);
        }
        ASSERT_TRUE(solver->SetInitialState(instance.start).ok());
      }
      for (int k = 0; k < kStages; ++k) {  // Also restarts their counters.
        solver->stage<TunableStage>(k).set(instance.stages[k]);
      }
      const int limit = chance(0.4) ? UniformInt(0, 6)(random) : 200;
      ASSERT_TRUE(solver->SetLimits(limit).ok());
      Trajectory guess = last.solution;
      if (chance(0.3)) guess = Build(shape, instance).MakeTrajectory();

      SolverConfig limited = config;
      limited.max_iterations = limit;
      limited.threads = 1;
      auto fresh = Solver::Create(Build(shape, instance), limited);
      ASSERT_TRUE(fresh.ok()) << fresh.status();
      SolveResult expected;
      bool throws = false;
      try {
        expected = fresh->Solve(guess);
      } catch (const std::runtime_error&) {
        throws = true;
      }
      try {
        solver->Solve(guess, &last);
        EXPECT_FALSE(throws);
      } catch (const std::runtime_error&) {
        EXPECT_TRUE(throws);
      }
      if (throws) {
        ++thrown;
        last.solution = guess;
      } else {
        ExpectSame(last, expected);
        if (last.status == SolveStatus::kConverged) {
          ExpectOptimal(shape, instance, last);
        }
        EXPECT_TRUE(last.solution.x.allFinite());
        EXPECT_TRUE(last.solution.lambda.allFinite()) << ToString(last.status);
        EXPECT_TRUE(last.solution.z.allFinite()) << ToString(last.status);
        ++(expected.status == SolveStatus::kConverged ? converged : others);
      }
      if (HasFailure()) return;
      for (Numbers& n : instance.stages) {
        n.undefined_after = n.throws_after = std::numeric_limits<int>::max();
      }
    }
  }
  EXPECT_GT(converged, 5);
  EXPECT_GT(others, 5);
  EXPECT_GT(thrown, 0);
}

// Limits that are equal, different or absent, by stage and by solve: a foot has
// no force in swing, and other limits in stance.
TEST_P(ReuseTest, SolvesLikeANewSolverWhenContactsSwitch) {
  constexpr int kStages = 9;
  const auto& [name, config, shape] = GetParam();
  if (!shape.bounds) return;
  std::mt19937 random = SeededRandom(300);
  const auto one_in = [&](int n) { return UniformInt(1, n)(random) == 1; };
  const auto contacts = [&](Instance instance) {
    for (Numbers& n : instance.stages) {
      n.speed = 3.0;
      if (one_in(3)) n.torque = one_in(2) ? kInfinity : 0.0;
      if (one_in(3)) n.row_upper = kInfinity;
      if (one_in(2)) n.slack = one_in(2) ? kInfinity : 0.5;
    }
    return instance;
  };
  auto solver =
      Solver::Create(Build(shape, contacts(Draw(kStages, random))), config);
  ASSERT_TRUE(solver.ok()) << solver.status();
  SolveResult last;
  int converged = 0;
  for (int pass = 0; pass < 40; ++pass) {
    SCOPED_TRACE("pass " + std::to_string(pass));
    const Instance instance = contacts(Draw(kStages, random));
    ASSERT_TRUE(solver->SetInitialState(instance.start).ok());
    for (int k = 0; k < kStages; ++k) {
      solver->stage<TunableStage>(k).set(instance.stages[k]);
    }
    auto fresh = Solver::Create(Build(shape, instance), config);
    ASSERT_TRUE(fresh.ok()) << fresh.status();
    const Trajectory guess = last.status == SolveStatus::kConverged
                                 ? last.solution
                                 : solver->MakeTrajectory();
    const SolveResult expected = fresh->Solve(guess);
    solver->Solve(guess, &last);
    ExpectSame(last, expected);
    if (last.status == SolveStatus::kConverged) {
      ++converged;
      ExpectOptimal(shape, instance, last);
    }
    if (HasFailure()) return;
  }
  EXPECT_GT(converged, 10);
}

// If one method solves a problem, none may call it infeasible. If it is
// infeasible, the user is told so.
TEST(VerdictsTest, MethodsDoNotContradictEachOther) {
  int solvable = 0, unsolved = 0, given_up = 0, infeasible = 0, unnamed = 0;
  for (int seed = 0; seed < 100; ++seed) {
    std::mt19937 random = SeededRandom(9000 + seed);
    const Instance instance = Draw(9, random);
    for (const Case& c : Cases()) {
      if (c.shape.parameters > 0 || !c.shape.bounds) continue;
      SCOPED_TRACE(c.name + " seed " + std::to_string(seed));
      const auto solve = [&](const SolverConfig& config) {
        auto solver = Solver::Create(Build(c.shape, instance), config);
        EXPECT_TRUE(solver.ok()) << solver.status();
        return solver->Solve(Build(c.shape, instance).MakeTrajectory());
      };
      const SolveStatus reference = solve(presets::FilterSqp()).status;
      const bool solved = reference == SolveStatus::kConverged;
      const SolveResult result = solve(c.config);
      if (result.status == SolveStatus::kConverged) {
        EXPECT_TRUE(solved);
        ExpectOptimal(c.shape, instance, result);
      } else if (solved) {
        EXPECT_NE(result.status, SolveStatus::kLocallyInfeasible);
        ++given_up;
      }
      ++(solved ? solvable : unsolved);
      if (reference == SolveStatus::kLocallyInfeasible) {
        ++infeasible;
        unnamed += result.status != SolveStatus::kLocallyInfeasible;
      }
    }
  }
  EXPECT_GT(solvable, 100);
  EXPECT_GT(unsolved, 100);
  EXPECT_LE(given_up, solvable / 100);
  EXPECT_GT(infeasible, 100);
  // Slp can need more than its 200 iterations.
  EXPECT_LE(unnamed, infeasible / 50);
}

TEST(VerdictsTest, AnUndefinedStateLeavesNoTrace) {
  std::mt19937 random = SeededRandom(3);
  const Instance instance = Draw(9, random);
  for (const Case& c : Cases()) {
    SCOPED_TRACE(c.name);
    auto solver = Solver::Create(Build(c.shape, instance), c.config);
    auto fresh = Solver::Create(Build(c.shape, instance), c.config);
    ASSERT_TRUE(solver.ok() && fresh.ok());
    const Trajectory guess = Build(c.shape, instance).MakeTrajectory();
    ASSERT_TRUE(
        solver->SetInitialState(Eigen::Vector2d(std::nan(""), 0.0)).ok());
    EXPECT_EQ(solver->Solve(guess).status, SolveStatus::kNumericalFailure);
    ASSERT_TRUE(solver->SetInitialState(instance.start).ok());
    const SolveResult result = solver->Solve(guess);
    const SolveResult expected = fresh->Solve(guess);
    EXPECT_STREQ(ToString(result.status), ToString(expected.status));
    EXPECT_NEAR(result.objective, expected.objective, 1e-6);
  }
}

// The largest difference, or infinity if one of them has no gains.
double Distance(const SolveResult& a, const SolveResult& b) {
  if (a.gains.empty() || a.gains.size() != b.gains.size()) return kInfinity;
  double largest = 0.0;
  for (size_t k = 0; k < a.gains.size(); ++k) {
    if (a.gains[k].size() == 0) continue;
    largest =
        std::max(largest, (a.gains[k] - b.gains[k]).cwiseAbs().maxCoeff());
  }
  return largest;
}

// Gains belong to the step that led to the returned iterate, or to the iterate
// itself. Gauss-Newton systems need no shift, so a solver without iterations
// finds the gains of any point.
TEST(GainsTest, FitTheSolutionIfAnEarlierPointIsReturned) {
  const Shape free{.bounds = false, .rows = false};
  SolverConfig config = Ilqr();
  config.mechanism = LineSearch{.max_corrections = 0};
  config.acceptance = MeritFunction{.armijo = 0.49};  // Full steps fail.
  SolverConfig returning = config;
  returning.tolerances.acceptable_factor = 1e12;
  int returned = 0;  // Results from further back.
  for (int series = 0; series < 100; ++series) {
    std::mt19937 random = SeededRandom(700 + series);
    Instance instance = Draw(30, random);
    instance.start = Eigen::Vector2d(3.0, UniformReal(-3.0, 3.0)(random));
    const double gravity = UniformReal(5.0, 30.0)(random);
    for (Numbers& n : instance.stages) n.gravity = gravity;
    auto path = Solver::Create(Build(free, instance), config);
    auto solver = Solver::Create(Build(free, instance), returning);
    auto still = Solver::Create(Build(free, instance), config);
    ASSERT_TRUE(path.ok() && solver.ok() && still.ok());
    ASSERT_TRUE(still->SetLimits(0).ok());
    const Trajectory guess = Build(free, instance).MakeTrajectory();
    // The solver may move the guess, for example onto the initial state.
    std::vector<Trajectory> iterates = {still->Solve(guess).solution};
    for (int limit = 1; limit < 40; ++limit) {
      SCOPED_TRACE("series " + std::to_string(series) + " limit " +
                   std::to_string(limit));
      ASSERT_TRUE(path->SetLimits(limit).ok());
      ASSERT_TRUE(solver->SetLimits(limit).ok());
      const SolveResult last = path->Solve(guess);
      if (last.status != SolveStatus::kMaxIterations) break;
      iterates.push_back(last.solution);
      const SolveResult result = solver->Solve(guess);
      size_t j = 0;
      while (j < iterates.size() && iterates[j].x != result.solution.x) ++j;
      ASSERT_LT(j, iterates.size());
      // The last step may have begun at the iterate before.
      if (j + 2 >= iterates.size()) continue;
      ++returned;
      const double here = Distance(result, still->Solve(iterates[j]));
      const double before =
          j == 0 ? here : Distance(result, still->Solve(iterates[j - 1]));
      EXPECT_LT(std::min(here, before), 1e-6) << "iterate " << j;
    }
  }
  EXPECT_GT(returned, 0);
}

// The bounds of u[0] move with the stages, or change by hand.
TEST(FeedbackTest, KnowsTheBoundsOfThisMoment) {
  std::mt19937 random = SeededRandom(5);
  Instance instance = Draw(6, random);
  for (int k = 0; k < 6; ++k) {
    instance.stages[k].torque = 1.0 + k;
    instance.stages[k].speed = 50.0;
    instance.stages[k].row_upper = 50.0;
  }
  const Shape shape;
  auto solver =
      Solver::Create(Build(shape, instance), presets::InteriorPoint());
  ASSERT_TRUE(solver.ok());
  SolveResult result = solver->Solve(Build(shape, instance).MakeTrajectory());
  ASSERT_EQ(result.status, SolveStatus::kConverged);
  // Gains that ask for more than any bound allows.
  for (Eigen::MatrixXd& gain : result.gains) gain.setConstant(1e3);
  const auto control = [&](int k) {
    const Eigen::VectorXd x =
        result.solution.state(k) + Eigen::Vector2d(1.0, 1.0);
    Eigen::VectorXd u(2);
    const absl::Status status = solver->Feedback(result, k, x, u);
    EXPECT_TRUE(status.ok()) << status;
    return u[0];
  };
  EXPECT_EQ(control(0), 1.0);
  ASSERT_TRUE(solver->ShiftHorizon().ok());
  EXPECT_EQ(control(0), 2.0);
  Numbers changed = instance.stages[2];
  changed.torque = 0.25;
  solver->stage<TunableStage>(1).set(changed);
  EXPECT_EQ(control(1), 0.25);
}

// The new stage has a soft row of a kind that QP solvers do not support.
TEST(ShiftHorizonReuseTest, AFailedShiftChangesNothing) {
  std::mt19937 random = SeededRandom(9);
  const Instance instance = Draw(6, random);
  const Shape shape;
  auto solver = Solver::Create(Build(shape, instance), presets::FilterSqp());
  auto fresh = Solver::Create(Build(shape, instance), presets::FilterSqp());
  ASSERT_TRUE(solver.ok() && fresh.ok());
  const Trajectory guess = Build(shape, instance).MakeTrajectory();
  const Shape soft{.soft = true};
  const absl::Status status = solver->ShiftHorizon(
      std::make_unique<TunableStage>(soft, false, instance.stages[0]), nullptr,
      nullptr);
  ASSERT_EQ(status.code(), absl::StatusCode::kInvalidArgument) << status;
  ExpectSame(solver->Solve(guess), fresh->Solve(guess));
  // It can still be shifted.
  ASSERT_TRUE(solver->ShiftHorizon().ok());
  ASSERT_TRUE(fresh->ShiftHorizon().ok());
  EXPECT_STREQ(ToString(solver->Solve(guess).status),
               ToString(fresh->Solve(guess).status));
}

// Each thread has a solver that has threads of its own, whose stages throw.
TEST(ThreadsReuseTest, SolversOnSeveralThreadsSurviveExceptions) {
  const Shape slow{.slow = true};
  std::vector<std::thread> threads;
  for (int t = 0; t < 3; ++t) {
    threads.emplace_back([&, t] {
      std::mt19937 random = SeededRandom(40 + t);
      Instance instance = Draw(9, random);
      SolverConfig config = presets::InteriorPoint();
      config.max_iterations = 8;
      auto fresh = Solver::Create(Build(slow, instance), config);
      config.threads = 3;
      auto solver = Solver::Create(Build(slow, instance), config);
      ASSERT_TRUE(solver.ok() && fresh.ok());
      const Trajectory guess = Build(slow, instance).MakeTrajectory();
      const SolveResult expected = fresh->Solve(guess);
      for (int pass = 0; pass < 6; ++pass) {
        for (int k = 0; k < 9; ++k) {
          Numbers numbers = instance.stages[k];
          if (pass % 2 == 0 && k > 2) numbers.throws_after = 3 + pass;
          solver->stage<TunableStage>(k).set(numbers);
        }
        if (pass % 2 == 0) {
          EXPECT_THROW(solver->Solve(guess), std::runtime_error);
        } else {
          ExpectSame(solver->Solve(guess), expected);
        }
      }
    });
  }
  for (std::thread& thread : threads) thread.join();
}

INSTANTIATE_TEST_SUITE_P(Presets, ReuseTest, testing::ValuesIn(Cases()),
                         [](const auto& info) { return info.param.name; });

}  // namespace
}  // namespace slop
