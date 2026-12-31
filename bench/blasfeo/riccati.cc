// Times one Riccati factorization and solve by talweg and by FATROP, on the
// same random linear-quadratic problems: 50 stages, n states, n / 2 controls, a
// fixed first state. Prints "<what> <n> <ns>"; bench/blasfeo.py makes the
// table.
//
// FATROP carries the right-hand side through its factorization, so the two are
// only comparable together. `solve` is another right-hand side with the same
// factors. FATROP gets a first stage without states, which is how its interface
// expresses that they are fixed.

#include "talweg/riccati/riccati.h"

#include <cstdio>
#include <memory>
#include <vector>

#include "bench/blasfeo/timing.h"
#include "talweg/riccati/random_ocp_test_util.h"

// After talweg's headers: BLASFEO defines short macros.
#include <fatrop/fatrop.hpp>
#include <fatrop/ocp/aug_system_solver.hpp>
#include <fatrop/ocp/hessian.hpp>
#include <fatrop/ocp/jacobian.hpp>
#include <fatrop/ocp/problem_info.hpp>

namespace {

constexpr int kStages = 50;

double error = 0.0;

void Report(const char* name, int n, double time) {
  std::printf("%s %d %.17g\n", name, n, time);
  std::fflush(stdout);
}

Eigen::VectorXd RightHandSide(const talweg::riccati::RandomOcp& ocp) {
  Eigen::VectorXd rhs =
      Eigen::VectorXd::Ones(ocp.system.num_steps() + ocp.system.num_rows());
  // The first state stays where it is.
  rhs.segment(ocp.system.num_steps(), ocp.layout.num_initial_rows).setZero();
  return rhs;
}

Eigen::VectorXd Talweg(const talweg::riccati::RandomOcp& ocp, int n) {
  const std::unique_ptr<talweg::KktSolver> solver = talweg::MakeRiccati();
  if (!solver->Analyze(ocp.system).ok()) std::abort();
  const Eigen::MatrixXd rhs = RightHandSide(ocp);
  Eigen::MatrixXd solution(rhs.rows(), 1);
  talweg::FactorResult result;
  Report("talweg_factor", n,
         bench::ShortestTime([&] { result = solver->Factor(ocp.system); }));
  if (result.status != talweg::FactorStatus::kOk) std::abort();
  Report("talweg_solve", n,
         bench::ShortestTime([&] { solver->Solve(rhs, solution); }));
  Report("talweg_both", n, bench::ShortestTime([&] {
           solver->Factor(ocp.system);
           solver->Solve(rhs, solution);
         }));
  return solution.col(0).head(ocp.system.num_steps());
}

Eigen::VectorXd Fatrop(const talweg::riccati::RandomOcp& ocp, int n) {
  using fatrop::OcpType;
  const auto& stages = ocp.offsets->stages;
  std::vector<int> nu, nx, none(kStages, 0);
  for (const talweg::StageOffsets& s : stages) {
    nu.push_back(static_cast<int>(s.nu));
    nx.push_back(nx.empty() ? 0 : static_cast<int>(s.nx));
  }
  const fatrop::ProblemDims<OcpType> dims(kStages, nu, nx, none, none);
  const fatrop::ProblemInfo<OcpType> info(dims);
  fatrop::Jacobian<OcpType> jacobian(dims);
  fatrop::Hessian<OcpType> hessian(dims);
  fatrop::AugSystemSolver<OcpType> solver(info);
  fatrop::VecRealAllocated dx(info.number_of_tangent_variables);
  fatrop::VecRealAllocated f(info.number_of_tangent_variables);
  fatrop::VecRealAllocated g(info.number_of_eq_constraints);
  fatrop::VecRealAllocated ds(info.number_of_slack_variables);
  fatrop::VecRealAllocated x(info.number_of_tangent_variables);
  fatrop::VecRealAllocated multipliers(info.number_of_eq_constraints);

  // [u, x] of FATROP's stage k in talweg's [x, u].
  const auto column = [&](int k, int i) {
    const int shift = static_cast<int>(stages[k].nx);
    return i < nu[k] ? shift + i : i - nu[k];
  };
  const auto entry = [&](int k, int i) {  // In FATROP's vectors.
    return i < nu[k] ? info.offsets_tangent_u[k] + i
                     : info.offsets_tangent_x[k] + i - nu[k];
  };
  const Eigen::VectorXd rhs = RightHandSide(ocp);
  for (int k = 0; k < kStages; ++k) {
    const talweg::StageOffsets& s = stages[k];
    const auto h = ocp.hessian.stage(k);
    const auto j = ocp.jacobian.stage(k);
    for (int i = 0; i < nu[k] + nx[k]; ++i) {
      const int row = column(k, i);
      for (int l = 0; l < nu[k] + nx[k]; ++l) {
        const int col = column(k, l);
        hessian.RSQrqt[k](i, l) = h(std::max(row, col), std::min(row, col));
      }
      dx(entry(k, i)) = ocp.system.diagonal[s.x + row];
      f(entry(k, i)) = -rhs[s.x + row];
      for (int l = 0; l < s.num_dynamics; ++l) {
        jacobian.BAbt[k](i, l) = j(l, row);
      }
    }
    for (int l = 0; l < s.num_dynamics; ++l) {
      g(info.offsets_g_eq_dyn[k] + l) =
          -rhs[ocp.system.num_steps() + s.dynamics + l];
    }
  }
  fatrop::LinsolReturnFlag flag;
  Report("fatrop_both", n, bench::ShortestTime([&] {
           flag = solver.solve(info, jacobian, hessian, dx, ds, f, g, x,
                               multipliers);
         }));
  if (flag != fatrop::SUCCESS) {
    std::fprintf(stderr, "FATROP failed: %d\n", flag);
    std::exit(1);
  }
  Eigen::VectorXd solution = Eigen::VectorXd::Zero(ocp.system.num_steps());
  for (int k = 0; k < kStages; ++k) {
    for (int i = 0; i < nu[k] + nx[k]; ++i) {
      solution[stages[k].x + column(k, i)] = x(entry(k, i));
    }
  }
  Report("fatrop_solve", n, bench::ShortestTime([&] {
           solver.solve_rhs(info, jacobian, hessian, ds, f, g, x, multipliers);
         }));
  return solution;
}

}  // namespace

int main() {
  for (int n : {4, 8, 12, 24, 36, 60}) {
    talweg::riccati::RandomOcpOptions options;
    options.uniform = true;
    options.num_stages = kStages;
    options.max_states = n;
    options.max_controls = n / 2;
    const talweg::riccati::RandomOcp ocp(options, 1);
    const Eigen::VectorXd ours = Talweg(ocp, n);
    const Eigen::VectorXd theirs = Fatrop(ocp, n);
    error = std::max(error, (ours - theirs).lpNorm<Eigen::Infinity>() /
                                ours.lpNorm<Eigen::Infinity>());
  }
  if (!(error < 1e-6)) {
    std::fprintf(stderr, "the solutions differ by %g\n", error);
    return 1;
  }
  return 0;
}
