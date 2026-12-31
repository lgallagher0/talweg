// Every combination of settings that the check lets through, on ten small
// problems. Presets are rows of a table; this looks at all the other rows. With
// TALWEG_COMBINATIONS=1 it prints how often each pair of choices works.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "talweg/problem/autodiff.h"
#include "talweg/problem/integrate.h"
#include "talweg/problem/nlp_builder.h"
#include "talweg/problem/ocp_problem.h"
#include "talweg/problem/stage_builder.h"
#include "talweg/solver/check_config.h"
#include "talweg/solver/solver.h"

namespace talweg {
namespace {

struct Problem {
  std::string name;
  std::function<absl::StatusOr<Solver>(const SolverConfig&)> create;
  ProblemTraits traits;
  Eigen::VectorXd guess;  // Empty: MakeTrajectory.
};

Problem Make(const std::string& name,
             const std::function<std::unique_ptr<Nlp>()>& build,
             const Eigen::VectorXd& guess) {
  return {name,
          [build](const SolverConfig& config) {
            return Solver::Create(build(), config);
          },
          GetTraits(*build()), guess};
}
Problem Make(const std::string& name,
             const std::function<OcpProblem()>& build) {
  return {name,
          [build](const SolverConfig& config) {
            return Solver::Create(build(), config);
          },
          GetTraits(build()),
          {}};
}

// Least squares of Rosenbrock's function, with a term that has no residual.
Problem Small(const std::string& name, Bounds bounds, Bounds disk, Bounds line,
              const Eigen::Vector2d& guess) {
  return Make(
      name,
      [=]() -> std::unique_ptr<Nlp> {
        NlpBuilder builder;
        const BlockId x = builder.AddVariables(2, bounds);
        builder.AddResidual("valley",
                            Autodiff(2,
                                     [](auto&& x, auto&& out) {
                                       out[0] = 10.0 * (x[1] - x[0] * x[0]);
                                       out[1] = 1.0 - x[0];
                                     }),
                            LeastSquares{}, {x});
        if (disk.upper.Expand(1)[0] < kInfinity) {
          builder.AddConstraint("disk",
                                Autodiff(1,
                                         [](auto&& x, auto&& out) {
                                           out[0] = x[0] * x[0] + x[1] * x[1];
                                         }),
                                disk, {x});
        }
        if (line.upper.Expand(1)[0] < kInfinity) {
          builder.AddConstraint(
              "line",
              Autodiff(1, [](auto&& x, auto&& out) { out[0] = x[0] + x[1]; }),
              line, {x});
        }
        return builder.Build();
      },
      guess);
}

Problem Swing(const std::string& name, double torque, bool goal, bool wall) {
  return Make(name, [=]() -> OcpProblem {
    auto ode = [](auto&& x, auto&& u, auto&& rate) {
      using std::sin;
      rate[0] = x[1];
      rate[1] = u[0] - 2.0 * sin(x[0]);
    };
    StageBuilder move(Euclidean(2), 1);
    move.SetDynamics(Integrate(Autodiff(2, ode), 0.2));
    move.AddResidual("effort", Autodiff(1, [](auto&&, auto&& u, auto&& out) {
                       out[0] = 0.3 * u[0];
                     }));
    if (torque < kInfinity) {
      move.SetControlBounds({.lower = -torque, .upper = torque});
    }
    if (wall) {
      move.AddConstraint(
          "wall",
          Autodiff(1, [](auto&& x, auto&& u,
                         auto&& out) { out[0] = x[1] + 0.1 * u[0] * u[0]; }),
          {.upper = 0.8});
    }
    StageBuilder last(Euclidean(2), 0);
    auto error = [](auto&& x, auto&&, auto&& out) {
      out[0] = x[0] - 1.0;
      out[1] = x[1];
    };
    if (goal) {
      last.AddConstraint("goal", Autodiff(2, error), Equal(0.0));
    } else {
      last.AddResidual("goal", Autodiff(2, error),
                       LeastSquares{.weight = 10.0});
    }
    OcpProblem problem(Eigen::Vector2d(0.0, 0.0));
    problem.AddStages(*move.Build(), 10);
    problem.AddStages(*last.Build(), 1);
    return problem;
  });
}

std::vector<Problem> Problems() {
  const Bounds none;
  const Eigen::Vector2d far(-1.2, 1.0);
  return {
      Small("free", none, none, none, far),
      Small("bounds", {.lower = -0.5, .upper = 0.8}, none, none,
            Eigen::Vector2d(-0.4, 0.7)),
      Small("disk", none, {.upper = 1.0}, none, far),
      Small("line", none, none, Equal(1.0), Eigen::Vector2d(0.5, -0.5)),
      Small("disk and line", {.lower = -2.0}, {.upper = 1.0}, Equal(0.7), far),
      Swing("swing", kInfinity, false, false),
      Swing("swing, torque", 1.5, false, false),
      Swing("swing, goal", kInfinity, true, false),
      Swing("swing, torque, goal", 2.5, true, false),
      Swing("swing, all", 2.5, true, true),
  };
}

template <typename T>
struct Choice {
  std::string name;
  T value;
};

TEST(CombinationsTest, WhatPassesTheCheckSolves) {
  const bool print = std::getenv("TALWEG_COMBINATIONS") != nullptr;
  const std::vector<Choice<Curvature>> curvatures = {
      {"GaussNewton", GaussNewton{}},
      {"ExactHessian", ExactHessian{}},
      {"QuasiNewton", QuasiNewton{}},
      {"LBfgs", LBfgs{}},
      {"ZeroCurvature", ZeroCurvature{}}};
  const std::vector<Choice<Mechanism>> mechanisms = {
      {"LineSearch", LineSearch{}},
      {"TrustRegion", TrustRegion{}},
      {"LevenbergMarquardt", LevenbergMarquardt{}}};
  const std::vector<Choice<Acceptance>> acceptances = {
      {"Merit", MeritFunction{}}, {"Filter", Filter{}}, {"Funnel", Funnel{}}};
  const std::vector<Choice<Relaxation>> relaxations = {
      {"NoRelaxation", NoRelaxation{}},
      {"Restoration", Restoration{}},
      {"Elastic", Elastic{}}};
  const std::vector<Choice<StepApplication>> steps = {
      {"LinearStep", LinearStep{}},
      {"Rollout", NonlinearRollout{}},
      {"GradualRollout", NonlinearRollout{.close_gaps_gradually = true}}};
  const std::vector<Choice<Subproblem>> subproblems = {
      {"Riccati", Riccati{}},
      {"Ldl", Ldl{}},
      {"Cholesky", Cholesky{}},
      {"Qp", QpSolver{.equality_step = false}},
      {"Eqp", QpSolver{.equality_step = true}},
      {"Lp", LpSolver{}},
      {"LpEqp", LpSolver{.equality_step = true}}};
  const std::vector<Choice<Handling>> handlings = {
      {"Exact", Exact{}},
      {"Al", AugmentedLagrangian{}},
      {"Barrier", Barrier{}}};
  const std::vector<Choice<Convexification>> convexifications = {
      {"Shift", Shift{}}, {"NoConvexification", NoConvexification{}}};

  std::map<std::string, std::pair<int, int>> pairs;  // Good, all.
  std::map<std::string, int> endings;
  int refused = 0;
  for (const Problem& problem : Problems()) {
    double best = kInfinity;
    struct Run {
      std::vector<std::string> names;
      SolveStatus status;
      double objective;
    };
    std::vector<Run> runs;
    const bool ocp = problem.guess.size() == 0;
    for (const auto& a : curvatures)
      for (const auto& b : mechanisms)
        for (const auto& c : acceptances)
          for (const auto& d : relaxations)
            for (const auto& e : steps)
              for (const auto& f : subproblems)
                for (const auto& g : handlings)
                  for (const auto& h : handlings)
                    for (const auto& i : handlings)
                      for (const auto& j : convexifications) {
                        if (!ocp && h.name != "Exact") continue;
                        SolverConfig config;
                        config.curvature = a.value;
                        config.mechanism = b.value;
                        config.acceptance = c.value;
                        config.relaxation = d.value;
                        config.step = e.value;
                        config.subproblem = f.value;
                        config.equalities = g.value;
                        config.dynamics = h.value;
                        config.inequalities = i.value;
                        config.convexification = j.value;
                        config.max_iterations = 300;
                        if (!CheckConfig(problem.traits, config).empty()) {
                          ++refused;
                          continue;
                        }
                        absl::StatusOr<Solver> solver = problem.create(config);
                        ASSERT_TRUE(solver.ok()) << solver.status();
                        const SolveResult result =
                            ocp ? solver->Solve(solver->MakeTrajectory())
                                : solver->Solve(problem.guess);
                        if (result.status == SolveStatus::kConverged) {
                          best = std::min(best, result.objective);
                        }
                        runs.push_back(
                            {{a.name, b.name, c.name, d.name, e.name, f.name,
                              "eq " + g.name, "dyn " + h.name, "ineq " + i.name,
                              j.name},
                             result.status,
                             result.objective});
                      }
    int good_runs = 0;
    for (const Run& run : runs) {
      const bool good = run.status == SolveStatus::kConverged &&
                        run.objective <= best + 1e-3 * (1.0 + std::abs(best));
      good_runs += good;
      ++endings[absl::StrCat(problem.name, ": ", ToString(run.status),
                             good ? ""
                             : run.status == SolveStatus::kConverged
                                 ? " elsewhere"
                                 : "")];
      for (size_t m = 0; m < run.names.size(); ++m) {
        for (size_t n = m; n < run.names.size(); ++n) {
          auto& [won, all] = pairs[run.names[m] + " + " + run.names[n]];
          won += good;
          ++all;
        }
      }
    }
    EXPECT_GT(good_runs, 0) << problem.name;
    if (print) {
      std::cout << problem.name << ": " << good_runs << " of " << runs.size()
                << ", best " << best << "\n";
    }
  }
  if (!print) return;
  std::cout << "refused " << refused << "\n";
  for (const auto& [name, count] : endings) {
    std::cout << "END " << name << " " << count << "\n";
  }
  for (const auto& [name, count] : pairs) {
    std::cout << "PAIR " << name << " | " << count.first << " / "
              << count.second << "\n";
  }
}

}  // namespace
}  // namespace talweg
