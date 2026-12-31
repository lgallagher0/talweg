// One iteration of iLQR, DDP and FDDP against the recursion as the papers write
// it, with derivatives by finite differences.

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "Eigen/Cholesky"
#include "gtest/gtest.h"
#include "talweg/core/random_test_util.h"
#include "talweg/problem/autodiff.h"
#include "talweg/problem/ocp_problem.h"
#include "talweg/problem/stage_builder.h"
#include "talweg/solver/presets.h"
#include "talweg/solver/solver.h"

namespace talweg {
namespace {

constexpr int kNx = 3;
constexpr int kNu = 2;
constexpr int kSteps = 7;

using Function = std::function<double(const Eigen::VectorXd&)>;

Eigen::VectorXd Gradient(const Function& f, Eigen::VectorXd z) {
  constexpr double kStep = 1e-5;
  Eigen::VectorXd gradient(z.size());
  for (Index i = 0; i < z.size(); ++i) {
    const double at = z[i];
    z[i] = at + kStep;
    const double above = f(z);
    z[i] = at - kStep;
    gradient[i] = (above - f(z)) / (2.0 * kStep);
    z[i] = at;
  }
  return gradient;
}

Eigen::MatrixXd Hessian(const Function& f, Eigen::VectorXd z) {
  constexpr double kStep = 1e-3;
  // Fourth order in the step.
  Eigen::MatrixXd hessian(z.size(), z.size());
  for (Index i = 0; i < z.size(); ++i) {
    const auto gradient = [&](double step) {
      Eigen::VectorXd moved = z;
      moved[i] += step;
      return Gradient(f, moved);
    };
    hessian.col(i) = (8.0 * (gradient(kStep) - gradient(-kStep)) -
                      gradient(2.0 * kStep) + gradient(-2.0 * kStep)) /
                     (12.0 * kStep);
  }
  return 0.5 * (hessian + hessian.transpose());
}

struct Numbers {
  double bend, couple, pull, target;
};

// Written for doubles and for dual numbers.
template <typename X, typename U, typename Next>
void Move(const Numbers& n, const X& x, const U& u, Next&& next) {
  using std::cos;
  using std::sin;
  next[0] = x[0] + 0.2 * x[1];
  next[1] = x[1] + 0.2 * (u[0] - n.bend * sin(x[0]) + n.couple * x[2] * u[1]);
  next[2] = x[2] + 0.2 * (u[1] * cos(x[0]) + 0.3 * u[0] * u[0] - 0.5 * x[2]);
}

template <typename X, typename U, typename Out>
void RunningCost(const Numbers& n, const X& x, const U& u, Out&& out) {
  using std::exp;
  using std::sqrt;
  out = 0.1 * x[0] * x[0] + 0.05 * x[1] * x[1] + 0.02 * x[2] * x[2] +
        0.2 * u[0] * u[0] + 0.15 * u[1] * u[1] +
        0.05 * sqrt(1.0 + (x[0] - u[1]) * (x[0] - u[1])) +
        0.01 * exp(0.3 * n.target * u[0]);
}

template <typename X, typename Out>
void FinalCost(const Numbers& n, const X& x, Out&& out) {
  using std::sqrt;
  auto offset = x[0] - n.target;
  out = n.pull * (sqrt(1.0 + offset * offset) + 0.5 * x[1] * x[1] +
                  0.3 * (x[2] - 0.4) * (x[2] - 0.4));
}

OcpProblem Build(const Numbers& n, const Eigen::VectorXd& start) {
  StageBuilder running(Euclidean(kNx), kNu);
  running.SetDynamics(Autodiff(
      kNx, [n](auto&& x, auto&& u, auto&& next) { Move(n, x, u, next); }));
  running.AddCost("running", Autodiff(1, [n](auto&& x, auto&& u, auto&& out) {
                    RunningCost(n, x, u, out[0]);
                  }));
  StageBuilder last(Euclidean(kNx), 0);
  last.AddCost("final", Autodiff(1, [n](auto&& x, auto&&, auto&& out) {
                 FinalCost(n, x, out[0]);
               }));
  OcpProblem problem(start);
  problem.AddStages(*running.Build(), kSteps);
  problem.AddStages(*last.Build(), 1);
  return problem;
}

// States, controls, and for the dynamics x[k + 1] = f(x[k], u[k]) the
// multipliers y[k].
struct Path {
  std::vector<Eigen::VectorXd> x, u, y;
};

Eigen::VectorXd Next(const Numbers& n, const Eigen::VectorXd& x,
                     const Eigen::VectorXd& u) {
  Eigen::VectorXd next(kNx);
  Move(n, x, u, next);
  return next;
}

struct Policy {
  std::vector<Eigen::VectorXd> feedforward;
  std::vector<Eigen::MatrixXd> feedback;
  double smallest_pivot = kInfinity;  // Of Q_uu.
};

// Gaps f(x, u) - x+ enter through V_x + V_xx gap, as in Mastalli et al. (2020).
Policy Backward(const Numbers& n, const Path& at, bool exact) {
  Policy policy;
  policy.feedforward.resize(kSteps);
  policy.feedback.resize(kSteps);
  const Function end = [&](const Eigen::VectorXd& x) {
    double cost;
    FinalCost(n, x, cost);
    return cost;
  };
  Eigen::VectorXd v = Gradient(end, at.x[kSteps]);
  Eigen::MatrixXd vv = Hessian(end, at.x[kSteps]);
  for (int k = kSteps - 1; k >= 0; --k) {
    Eigen::VectorXd z(kNx + kNu);
    z << at.x[k], at.u[k];
    const auto split = [](const Eigen::VectorXd& w) {
      return std::pair<Eigen::VectorXd, Eigen::VectorXd>(w.head(kNx),
                                                         w.tail(kNu));
    };
    const auto next = [&](const Eigen::VectorXd& w) {
      const auto [x, u] = split(w);
      return Next(n, x, u);
    };
    Eigen::MatrixXd f(kNx, kNx + kNu);
    for (int i = 0; i < kNx; ++i) {
      f.row(i) = Gradient([&](const auto& w) { return next(w)[i]; }, z);
    }
    const Function cost = [&](const Eigen::VectorXd& w) {
      const auto [x, u] = split(w);
      double value;
      RunningCost(n, x, u, value);
      return value;
    };
    const Function lagrangian = [&](const Eigen::VectorXd& w) {
      return cost(w) + (exact ? at.y[k].dot(next(w)) : 0.0);
    };
    const Eigen::VectorXd gap = next(z) - at.x[k + 1];
    const Eigen::VectorXd q =
        Gradient(cost, z) + f.transpose() * (v + vv * gap);
    const Eigen::MatrixXd qq = Hessian(lagrangian, z) + f.transpose() * vv * f;
    const Eigen::MatrixXd q_uu = qq.bottomRightCorner(kNu, kNu);
    const Eigen::MatrixXd q_ux = qq.bottomLeftCorner(kNu, kNx);
    const Eigen::LLT<Eigen::MatrixXd> llt(q_uu);
    policy.smallest_pivot = std::min(policy.smallest_pivot,
                                     llt.info() == Eigen::Success
                                         ? llt.matrixLLT().diagonal().minCoeff()
                                         : 0.0);
    policy.feedforward[k] = -llt.solve(q.tail(kNu));
    policy.feedback[k] = -llt.solve(q_ux);
    v = q.head(kNx) + q_ux.transpose() * policy.feedforward[k];
    vv = qq.topLeftCorner(kNx, kNx) + q_ux.transpose() * policy.feedback[k];
  }
  return policy;
}

Path Forward(const Numbers& n, const Path& at, const Policy& policy,
             double alpha) {
  Path path = at;
  for (int k = 0; k < kSteps; ++k) {
    path.u[k] = at.u[k] + alpha * policy.feedforward[k] +
                policy.feedback[k] * (path.x[k] - at.x[k]);
    path.x[k + 1] = Next(n, path.x[k], path.u[k]) -
                    (1.0 - alpha) * (Next(n, at.x[k], at.u[k]) - at.x[k + 1]);
  }
  return path;
}

TEST(TextbookTest, OneIterationIsTheSame) {
  int full = 0, shortened = 0;
  for (int seed = 0; seed < 60; ++seed) {
    std::mt19937 random = SeededRandom(seed);
    const auto uniform = [&](double low, double high) {
      return UniformReal(low, high)(random);
    };
    const auto vector = [&](Index size, double largest) {
      Eigen::VectorXd v(size);
      for (double& e : v) e = uniform(-largest, largest);
      return v;
    };
    const Numbers n{.bend = uniform(-6.0, 6.0),
                    .couple = uniform(-2.0, 2.0),
                    .pull = uniform(1.0, 30.0),
                    .target = uniform(-2.0, 2.0)};
    const Eigen::VectorXd start = vector(kNx, 1.5);
    Path guess;
    guess.x.push_back(start);
    for (int k = 0; k < kSteps; ++k) {
      guess.x.push_back(vector(kNx, 1.0));
      guess.u.push_back(vector(kNu, 1.0));
      guess.y.push_back(vector(kNx, 0.1));
    }
    for (const std::string method : {"iLQR", "DDP", "FDDP", "exact FDDP"}) {
      SCOPED_TRACE(method + " seed " + std::to_string(seed));
      const bool gaps = method.find("FDDP") != std::string::npos;
      const bool exact = method == "DDP" || method == "exact FDDP";
      SolverConfig config = presets::Ddp();
      config.step = NonlinearRollout{.close_gaps_gradually = gaps};
      if (!exact) config.curvature = GaussNewton{};
      config.scaling = NoScaling{};
      config.max_iterations = 1;
      std::get<LineSearch>(config.mechanism).shrink = 0.5;

      Path at = guess;
      for (int k = 0; k < kSteps && !gaps; ++k) {
        at.x[k + 1] = Next(n, at.x[k], at.u[k]);
      }
      const Policy policy = Backward(n, at, exact);
      if (policy.smallest_pivot < 0.05) continue;  // Would be shifted.

      OcpProblem problem = Build(n, start);
      Trajectory trajectory = problem.MakeTrajectory();
      for (int k = 0; k <= kSteps; ++k) {
        trajectory.state(k) = guess.x[k];
        if (k < kSteps) trajectory.control(k) = guess.u[k];
      }
      trajectory.lambda.setZero(kNx * (kSteps + 1));
      for (int k = 0; k < kSteps; ++k) {
        trajectory.lambda.segment(kNx * (k + 1), kNx) = guess.y[k];
      }
      auto solver = Solver::Create(std::move(problem), config);
      ASSERT_TRUE(solver.ok()) << solver.status();
      const SolveResult result = solver->Solve(trajectory);
      ASSERT_EQ(result.stats.iterations, 1);
      if (result.stats.max_regularization > 0.0) continue;

      double best = kInfinity;
      double best_alpha = 0.0;
      for (double alpha = 1.0; alpha > 1e-4; alpha *= 0.5) {
        const Path path = Forward(n, at, policy, alpha);
        double error = 0.0;
        for (int k = 0; k <= kSteps; ++k) {
          error = std::max(
              error,
              (path.x[k] - result.solution.state(k)).lpNorm<Eigen::Infinity>());
          if (k == kSteps) break;
          error = std::max(error, (path.u[k] - result.solution.control(k))
                                      .lpNorm<Eigen::Infinity>());
        }
        if (error < best) {
          best = error;
          best_alpha = alpha;
        }
      }
      EXPECT_LT(best, 1e-4) << "alpha " << best_alpha;
      ++(best_alpha == 1.0 ? full : shortened);
      ASSERT_GE(result.gains.size(), static_cast<size_t>(kSteps));
      for (int k = 0; k < kSteps; ++k) {
        EXPECT_LT(
            (result.gains[k] - policy.feedback[k]).lpNorm<Eigen::Infinity>(),
            1e-5)
            << "stage " << k;
      }
    }
  }
  EXPECT_GT(full, 20);
  EXPECT_GT(shortened, 10);
}

}  // namespace
}  // namespace talweg
