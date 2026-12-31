// Time of one factorization and one solve of random control problems, for the
// Riccati solver and for sparse LDL solvers of the same system.
//
//   tw run bench_riccati -p release      indicative
//   tw time riccati                      with the machine to itself

#include "talweg/riccati/riccati.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "talweg/linalg/backends.h"
#include "talweg/linalg/kkt.h"
#include "talweg/riccati/random_ocp_test_util.h"

namespace talweg {
namespace {

using riccati::RandomOcp;
using riccati::RandomOcpOptions;

// Shortest time of a call, in microseconds. The shortest is the least disturbed
// by other processes.
template <typename Function>
double Time(const Function& function) {
  using Clock = std::chrono::steady_clock;
  double best = 1e30;
  double total = 0.0;
  for (int i = 0; i < 5 || (total < 2e5 && i < 2000); ++i) {
    const auto start = Clock::now();
    function();
    const double time =
        std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    best = std::min(best, time);
    total += time;
  }
  return best;
}

void Measure(const std::string& problem, const std::string& name,
             absl::StatusOr<std::unique_ptr<KktSolver>> solver,
             const RandomOcp& ocp) {
  if (!solver.ok() || *solver == nullptr) return;
  if (!(*solver)->Analyze(ocp.system).ok()) return;
  const Index size = ocp.system.num_steps() + ocp.system.num_rows();
  const Eigen::MatrixXd rhs = Eigen::MatrixXd::Ones(size, 1);
  Eigen::MatrixXd solution(size, 1);
  FactorResult result;
  SolveQuality quality;
  const double factor = Time([&] { result = (*solver)->Factor(ocp.system); });
  const double solve = Time([&] { quality = (*solver)->Solve(rhs, solution); });
  const double stages = static_cast<double>(ocp.offsets->stages.size());
  std::printf("%-26s %-9s %10.1f %10.1f %10.1f %10.3f %6s %3d %9.1e\n",
              problem.c_str(), name.c_str(), factor, solve, factor + solve,
              (factor + solve) / stages,
              result.status == FactorStatus::kOk ? "ok" : "BAD",
              quality.refinements, quality.error);
  std::fflush(stdout);
}

void Main() {
  struct Rows {
    std::string name;
    int count;
    std::vector<RowKind> kinds;
    double regularized_dynamics;
  };
  const std::vector<Rows> all_rows = {
      {"bounds", 0, {RowKind::kRegularized}, 0.0},
      {"barrier rows", 4, {RowKind::kRegularized}, 0.0},
      {"exact row", 1, {RowKind::kExact}, 0.0},
      {"aug. Lagrangian", 4, {RowKind::kRegularized}, 1.0},
  };
  std::printf("%-26s %-9s %10s %10s %10s %10s\n", "microseconds", "", "factor",
              "solve", "both", "per stage");
  for (const Rows& rows : all_rows) {
    for (auto [nx, nu] : {std::pair(4, 1), {12, 4}, {24, 12}}) {
      // With one control, the exact row would leave nothing to stabilize the
      // unstable random dynamics with, and solutions reach 1e150.
      if (rows.kinds[0] == RowKind::kExact) nu = std::max(nu, 2);
      for (int horizon : {50, 500}) {
        RandomOcpOptions options;
        options.uniform = true;
        options.num_stages = horizon + 1;
        options.max_states = nx;
        options.max_controls = nu;
        options.max_constraints = rows.count;
        options.row_kinds = rows.kinds;
        options.regularized_dynamics = rows.regularized_dynamics;
        RandomOcp ocp(options, 1);
        // The last stage has no controls to meet exact rows with.
        const StageOffsets& last = ocp.offsets->stages.back();
        for (Index i = 0; i < last.num_constraints; ++i) {
          if (rows.kinds[0] == RowKind::kExact) {
            ocp.system.kinds[last.constraints + i] = RowKind::kInactive;
          }
        }
        char problem[64];
        std::snprintf(problem, sizeof(problem), "%s %d,%d x%d",
                      rows.name.c_str(), nx, nu, horizon);
        Measure(problem, "riccati", MakeRiccati(), ocp);
        Measure(problem, "mumps", MakeLdl(LdlBackend::kMumps), ocp);
      }
    }
  }
}

}  // namespace
}  // namespace talweg

int main() {
  talweg::Main();
  return 0;
}
