// Where the instructions of a solve go: to the problem's functions, to what the
// evaluator does around them, or elsewhere.
//
//   tw run bench_evaluation -p release [problem...]
//
// The default is the `long` family, which `tw bench ocp` exports first. One
// evaluation is measured on its own and multiplied by the solve's counts.

#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bench/common/instructions.h"
#include "bench/ocp/compiled_stage.h"
#include "slop/problem/evaluator.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace {

using slop::ConstVectorRef;
using slop::Index;
using slop::MatrixRef;
using slop::VectorRef;

constexpr int kRepeats = 20;

// Instructions per call of each kind, for the whole horizon.
struct Cost {
  double values = 0.0;
  double derivatives = 0.0;
  double hessian = 0.0;

  double Total(const slop::EvaluationCounts& counts) const {
    return values * counts.objective + derivatives * counts.gradient +
           hessian * counts.hessian;
  }
};

template <typename Values, typename Derivatives, typename Hessian>
Cost Measure(const Values& values, const Derivatives& derivatives,
             const Hessian& hessian) {
  Cost cost;
  for (int i = -1; i < kRepeats; ++i) {  // The first one is not counted.
    const auto start = static_cast<double>(bench::Instructions());
    values(i & 1);
    const auto second = static_cast<double>(bench::Instructions());
    derivatives(i & 1);
    const auto third = static_cast<double>(bench::Instructions());
    hessian(i & 1);
    const auto end = static_cast<double>(bench::Instructions());
    if (i < 0) continue;
    cost.values += (second - start) / kRepeats;
    cost.derivatives += (third - second) / kRepeats;
    cost.hessian += (end - third) / kRepeats;
  }
  return cost;
}

// Calls the stages as the evaluator has to, and does nothing else.
Cost MeasureStages(slop::OcpProblem& problem, const Eigen::VectorXd points[2],
                   const Eigen::VectorXd& weights) {
  struct Memory {
    Eigen::VectorXd residuals, next, constraints, gradient;
    Eigen::MatrixXd residual_jacobian, rows, hessian;
    Index x, dynamics;
  };
  std::vector<Memory> memory;
  Index x = 0;
  Index row = static_cast<Index>(problem.initial_fixed().size());
  const Index np = problem.stage(0).structure().num_parameters;
  for (Index k = 0; k < problem.num_stages(); ++k) {
    const slop::StageStructure& s = problem.stage(k).structure();
    const Index n = s.state->tangent_size() + s.num_controls + np;
    const Index nr = s.residuals.empty() ? 0 : s.residuals[0].size;
    const Index nc = s.constraints.empty() ? 0 : s.constraints[0].lower.size();
    const Index nd = s.next_state == nullptr ? 0 : s.next_state->tangent_size();
    memory.push_back({Eigen::VectorXd(nr),
                      Eigen::VectorXd(nd == 0 ? 0 : s.next_state->point_size()),
                      Eigen::VectorXd(nc), Eigen::VectorXd(n),
                      Eigen::MatrixXd::Zero(nr, n),
                      Eigen::MatrixXd::Zero(nd + nc, n),
                      Eigen::MatrixXd::Zero(n, n), x, row});
    x += s.state->point_size() + s.num_controls;
    row += nd + nc;
  }
  const auto for_each = [&](int which, const auto& f) {
    const Eigen::VectorXd& z = points[which];
    for (Index k = 0; k < problem.num_stages(); ++k) {
      const slop::StageStructure& s = problem.stage(k).structure();
      const Index nx = s.state->point_size();
      f(problem.stage(k), memory[k],
        slop::StagePoint{k, z.segment(memory[k].x, nx),
                         z.segment(memory[k].x + nx, s.num_controls),
                         z.tail(np)});
    }
  };
  return Measure(
      [&](int which) {
        for_each(which,
                 [](slop::Stage& stage, Memory& m, const slop::StagePoint& at) {
                   stage.NewPoint(at);
                   stage.Cost(at, nullptr);
                   if (m.residuals.size() > 0)
                     stage.Residuals(at, m.residuals, nullptr);
                   if (m.next.size() > 0) stage.Dynamics(at, m.next, nullptr);
                   if (m.constraints.size() > 0) {
                     stage.Constraints(at, m.constraints, nullptr);
                   }
                 });
      },
      [&](int which) {
        for_each(which,
                 [](slop::Stage& stage, Memory& m, const slop::StagePoint& at) {
                   VectorRef gradient = m.gradient;
                   stage.Cost(at, &gradient);
                   MatrixRef residuals = m.residual_jacobian;
                   if (m.residuals.size() > 0) {
                     stage.Residuals(at, m.residuals, &residuals);
                   }
                   const Index nc = m.constraints.size();
                   const Index nd = m.rows.rows() - nc;
                   const MatrixRef rows = m.rows;
                   MatrixRef dynamics = rows.Block(0, 0, nd, rows.cols());
                   MatrixRef constraints = rows.Block(nd, 0, nc, rows.cols());
                   if (nd > 0) stage.Dynamics(at, m.next, &dynamics);
                   if (nc > 0)
                     stage.Constraints(at, m.constraints, &constraints);
                 });
      },
      [&](int which) {
        for_each(which, [&](slop::Stage& stage, Memory& m,
                            const slop::StagePoint& at) {
          const Index nc = m.constraints.size();
          const Index nd = m.rows.rows() - nc;
          stage.LagrangianHessian(at,
                                  {1.0, weights.segment(m.dynamics, nd),
                                   weights.segment(m.dynamics + nd, nc)},
                                  m.hessian);
          if (m.residuals.size() > 0) {
            stage.ResidualHessian(at, m.residuals, m.hessian);
          }
        });
      });
}

Cost MeasureEvaluator(slop::Evaluator& evaluator,
                      const Eigen::VectorXd points[2],
                      const Eigen::VectorXd& weights) {
  slop::Values values;
  bool good = true;
  evaluator.StartSolve();
  const Cost cost = Measure(
      [&](int which) {
        good = evaluator.EvaluateValues(points[which], &values) && good;
      },
      [&](int which) {
        good = evaluator.EvaluateDerivatives(points[which]) && good;
      },
      [&](int) { good = evaluator.EvaluateHessian({}, weights) && good; });
  if (!good) std::printf("  (not finite at the test point)\n");
  return cost;
}

int Run(const std::vector<std::string>& names) {
  std::printf("%-24s%7s | %-23s | %-23s | %-23s | %s\n", "", "", "values",
              "derivatives", "Hessian", "share of a solve");
  std::printf("%-24s%7s | %11s%12s | %11s%12s | %11s%12s | %10s%10s%10s%12s\n",
              "instructions per stage", "stages", "functions", "evaluator",
              "functions", "evaluator", "functions", "evaluator", "functions",
              "evaluator", "rest", "per stage");
  for (const std::string& name : names) {
    const auto ocp = bench::CompiledOcp::LoadById(name);
    slop::OcpProblem problem = bench::MakeOcpProblem(ocp);
    const slop::Trajectory guess = bench::MakeGuess(*ocp, problem);
    auto solver = slop::Solver::Create(bench::MakeOcpProblem(ocp),
                                       slop::presets::InteriorPoint());
    if (!solver.ok()) {
      std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
      return 1;
    }
    solver->SetLimits(1).IgnoreError();
    solver->Solve(guess);
    solver->SetLimits(500).IgnoreError();
    const int64_t start = bench::Instructions();
    const slop::SolveResult result = solver->Solve(guess);
    const auto total = static_cast<double>(bench::Instructions() - start);
    const slop::EvaluationCounts& counts = result.stats.evaluations;

    // Two points, so that nothing is cached: the solution and one beside it.
    const Eigen::VectorXd points[2] = {result.solution.x,
                                       result.solution.x * (1.0 + 1e-6)};
    const Eigen::VectorXd& weights = result.solution.lambda;
    const auto n = static_cast<double>(problem.num_stages());
    const Cost inner = MeasureStages(problem, points, weights);
    auto evaluator = slop::MakeEvaluator(std::move(problem), {});
    if (!evaluator.ok()) return 1;
    const Cost outer = MeasureEvaluator(**evaluator, points, weights);
    const double functions = inner.Total(counts);
    const double evaluation = outer.Total(counts);
    std::printf(
        "%-24s%7.0f | %11.0f%12.0f | %11.0f%12.0f | %11.0f%12.0f | "
        "%9.1f%%%9.1f%%%9.1f%%%12.0f\n",
        name.c_str(), n, inner.values / n, (outer.values - inner.values) / n,
        inner.derivatives / n, (outer.derivatives - inner.derivatives) / n,
        inner.hessian / n, (outer.hessian - inner.hessian) / n,
        100.0 * functions / total, 100.0 * (evaluation - functions) / total,
        100.0 * (total - evaluation) / total, total / n);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> names(argv + 1, argv + argc);
  if (names.empty()) {
    names = {"pendulum_n500",        "pendulum_n2000",
             "pendulum_n8000",       "vanderpol_long1000",
             "vanderpol_long5000",   "hypersensitive_t100",
             "hypersensitive_t1000", "spheres3d_n600"};
  }
  try {
    return Run(names);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
