// Times the linear solvers on typical KKT systems, or on systems that
// SubproblemView::Write saved. Those are compared with the reference solver
// too.
//
//   tw run bench_linalg -p release [file...]
//
// Microseconds: planning, one factorization, one solve with refinement.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "talweg/linalg/backends.h"
#include "talweg/linalg/kkt_test_util.h"
#include "talweg/solver/subproblem_io.h"

namespace talweg {
namespace {

double Microseconds(auto&& run) {
  using Clock = std::chrono::steady_clock;
  double best = 1e30;
  double total = 0.0;
  for (int i = 0; i < 1000 && (i < 3 || total < 5e4); ++i) {
    const auto start = Clock::now();
    run();
    const double time =
        std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    best = std::min(best, time);
    total += time;
  }
  return best;
}

void Time(const std::string& name, const char* solver_name,
          absl::StatusOr<std::unique_ptr<KktSolver>> solver, TestSystem& test) {
  if (!solver.ok()) return;
  absl::Status status;
  const double analyze =
      Microseconds([&] { status = (*solver)->Analyze(test.system); });
  if (!status.ok()) return;
  FactorResult result;
  const double factor =
      Microseconds([&] { result = (*solver)->Factor(test.system); });
  Eigen::MatrixXd v(test.rhs.size(), 1);
  SolveQuality quality;
  const double solve =
      Microseconds([&] { quality = (*solver)->Solve(test.rhs, v); });
  printf("%-28s %-15s %10.1f %10.1f %10.1f  status %d, %d refinements, %.0e\n",
         name.c_str(), solver_name, analyze, factor, solve,
         static_cast<int>(result.status), quality.refinements, quality.error);
  fflush(stdout);
}

void TimeAll(const std::string& name, TestSystem& test, bool dense,
             bool exact) {
  const Index size = test.rhs.size();
  if (dense || size <= 700) {
    Time(name, "dense LDL", MakeLdl(LdlBackend::kDense), test);
    if (!exact) {
      Time(name, "dense Cholesky", MakeCholesky(CholeskyBackend::kDense), test);
    }
  }
  if (dense) return;
  Time(name, "MUMPS", MakeLdl(LdlBackend::kMumps), test);
  if (!exact) {
    Time(name, "sparse Cholesky", MakeCholesky(CholeskyBackend::kSparse), test);
  }
}

// A discretized optimal control problem of a heat equation on a side x side
// grid: a state and a control at each point, and one equation.
std::unique_ptr<TestSystem> Grid(Index side, bool exact) {
  auto test = std::make_unique<TestSystem>();
  const Index m = side * side;
  SparsityPattern hessian, jacobian;
  for (Index i = 0; i < 2 * m; ++i) hessian.nonzeros.emplace_back(i, i);
  std::vector<double> values;
  for (Index r = 0; r < side; ++r) {
    for (Index c = 0; c < side; ++c) {
      const Index i = r * side + c;
      const auto add = [&](Index j, double value) {
        jacobian.nonzeros.emplace_back(i, j);
        values.push_back(value);
      };
      add(i, 4.0);
      add(m + i, -1.0);
      if (r > 0) add(i - side, -1.0);
      if (r + 1 < side) add(i + side, -1.0);
      if (c > 0) add(i - 1, -1.0);
      if (c + 1 < side) add(i + 1, -1.0);
    }
  }
  test->hessian = StoredMatrix::Sparse(2 * m, 2 * m, hessian, true);
  test->hessian.values().head(m).setConstant(1.0);
  test->hessian.values().tail(m).setConstant(1e-3);
  test->jacobian = StoredMatrix::Sparse(m, 2 * m, jacobian);
  std::copy(values.begin(), values.end(), test->jacobian.values().begin());
  test->system.hessian = &test->hessian;
  test->system.jacobian = &test->jacobian;
  test->system.Reset();
  if (!exact) {
    test->system.kinds.assign(m, RowKind::kRegularized);
    test->system.d.setConstant(1e-4);
  }
  test->rhs = Eigen::VectorXd::Ones(3 * m);
  return test;
}

void Run() {
  std::mt19937 random(1);
  printf("%-28s %-15s %10s %10s %10s\n", "system", "solver", "analyze",
         "factor", "solve");
  for (bool exact : {true, false}) {
    const std::string kind = exact ? "exact " : "soft ";
    for (Index n : {5, 10, 30, 100, 300}) {
      TestSystemOptions options;
      options.num_steps = n;
      options.num_rows = n / 2;
      options.soft_rows = !exact;
      options.exact_rows = exact;
      TimeAll(kind + "dense n=" + std::to_string(n),
              *MakeTestSystem(options, random), true, exact);
      options.layout = TestLayout::kSparse;
      if (n > 100) continue;
      TimeAll(kind + "sparse n=" + std::to_string(n),
              *MakeTestSystem(options, random), false, exact);
    }
    for (const auto& [stages, nx, nu] : std::vector<std::array<Index, 3>>{
             {20, 4, 1}, {50, 12, 4}, {1000, 6, 3}, {200, 36, 12}}) {
      TestSystemOptions options;
      options.layout = TestLayout::kOcp;
      options.num_stages = stages;
      options.num_states = nx;
      options.num_controls = nu;
      options.soft_rows = !exact;
      options.exact_rows = exact;
      TimeAll(kind + "ocp " + std::to_string(stages) + "x(" +
                  std::to_string(nx) + "+" + std::to_string(nu) + ")",
              *MakeTestSystem(options, random), false, exact);
    }
    for (Index side : {20, 70, 160}) {
      TimeAll(kind + "grid n=" + std::to_string(2 * side * side),
              *Grid(side, exact), false, exact);
    }
  }
}

bool Replay(const std::string& path) {
  const auto saved = ReadSubproblem(path);
  if (!saved.ok() || !(*saved)->kkt.has_value()) {
    fprintf(stderr, "%s: %s\n", path.c_str(),
            saved.ok() ? "not a KKT system"
                       : std::string(saved.status().message()).c_str());
    return false;
  }
  const KktSystem& system = *(*saved)->kkt;
  const Eigen::VectorXd& rhs = (*saved)->rhs;
  printf("%s: %ld variables, %ld rows\n", path.c_str(),
         static_cast<long>(system.num_steps()),
         static_cast<long>(system.num_rows()));
  const auto run = [&](const char* name,
                       absl::StatusOr<std::unique_ptr<KktSolver>> solver) {
    if (!solver.ok()) return;
    if (system.low_rank != nullptr) solver = WithLowRank(*std::move(solver));
    if (!(*solver)->Analyze(system).ok()) return;
    FactorResult result;
    const double factor =
        Microseconds([&] { result = (*solver)->Factor(system); });
    printf("  %-15s %10.1f us, status %d", name, factor,
           static_cast<int>(result.status));
    if (result.inertia.has_value()) {
      printf(", inertia %ld %ld %ld",
             static_cast<long>(result.inertia->positive),
             static_cast<long>(result.inertia->negative),
             static_cast<long>(result.inertia->zero));
    }
    if (result.status != FactorStatus::kFailed) {
      Eigen::MatrixXd v(rhs.size(), 1);
      printf(", error %.0e", (*solver)->Solve(rhs, v).error);
    }
    printf("\n");
  };
  if (rhs.size() <= 1000) {
    run("reference", MakeReferenceKktSolver());
    run("dense LDL", MakeLdl(LdlBackend::kDense));
  }
  run("MUMPS", MakeLdl(LdlBackend::kMumps));
  run("dense Cholesky", MakeCholesky(CholeskyBackend::kDense));
  run("sparse Cholesky", MakeCholesky(CholeskyBackend::kSparse));
  return true;
}

}  // namespace
}  // namespace talweg

int main(int argc, char** argv) {
  if (argc == 1) talweg::Run();
  bool ok = true;
  for (int i = 1; i < argc; ++i) ok = talweg::Replay(argv[i]) && ok;
  return ok ? 0 : 1;
}
