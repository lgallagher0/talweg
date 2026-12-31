// Iterations must not allocate. Eigen reports its own allocations, and the
// operators below count all others.

#include <atomic>
#include <cstdlib>
#include <functional>
#include <memory>
#include <new>
#include <utility>

#include "gtest/gtest.h"
#include "talweg/core/allocation_test_util.h"
#include "talweg/problem/autodiff.h"
#include "talweg/problem/stage_builder.h"
#include "talweg/problem/test_problems_test_util.h"
#include "talweg/solver/newton.h"
#include "talweg/solver/presets.h"
#include "talweg/solver/solver.h"

// The thread sanitizer brings its own operators, which cannot be replaced.
#if defined(__SANITIZE_THREAD__)
#define TALWEG_COUNTS_ALLOCATIONS 0
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define TALWEG_COUNTS_ALLOCATIONS 0
#endif
#endif
#ifndef TALWEG_COUNTS_ALLOCATIONS
#define TALWEG_COUNTS_ALLOCATIONS 1
#endif

namespace {
std::atomic<int> num_allocations = 0;
}  // namespace

#if TALWEG_COUNTS_ALLOCATIONS
void* operator new(size_t size) {
  ++num_allocations;
  if (void* p = std::malloc(size)) return p;
  throw std::bad_alloc();
}
// The standard library's sort uses this one.
void* operator new(size_t size, const std::nothrow_t&) noexcept {
  ++num_allocations;
  return std::malloc(size);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
#endif

namespace talweg {
namespace {

// The reference solver, which may allocate.
class ExcusedKktSolver final : public KktSolver {
 public:
  absl::Status Analyze(const KktSystem&) override { return absl::OkStatus(); }

 protected:
  FactorResult DoFactor(const KktSystem& system) override {
    const Excuse excuse;
    return solver_->Factor(system);
  }
  void SolveFactored(Eigen::Ref<Eigen::MatrixXd> rhs) override {
    const Excuse excuse;
    Eigen::MatrixXd solution(rhs.rows(), rhs.cols());
    solver_->Solve(rhs, solution);
    rhs = solution;
  }

 private:
  struct Excuse {
    Excuse() : allowed(EigenAllocationAllowed()) { AllowEigenAllocation(true); }
    ~Excuse() {
      AllowEigenAllocation(allowed);
      num_allocations = before;
    }
    bool allowed;
    int before = num_allocations;
  };
  std::unique_ptr<KktSolver> solver_ = MakeReferenceKktSolver();
};

void ExpectNoAllocation(const SolverConfig& config, const Eigen::Vector2d& x) {
  auto problem = std::make_unique<DiskRosenbrock>();
  // An equality, which makes the search bend and correct its steps.
  problem->mutable_structure().constraints[0].lower[0] = 2.0;
  auto evaluator = *MakeEvaluator(std::move(problem), {});
  evaluator->StartSolve();
  const ProblemInfo& info = evaluator->info();
  Formulation formulation(&info, AssignTreatments(info, config), {});
  ExcusedKktSolver kkt_solver;
  SolveStats stats;
  ObserverList observers;
  const auto hessian_model = MakeHessianModel(config, *evaluator);
  const auto step_solver = MakeKktStepSolver(config, *evaluator);
  const auto applier = MakeLinearStep();
  const auto mechanism = MakeLineSearch(std::get<LineSearch>(config.mechanism));
  const auto acceptance =
      MakeMeritFunction(std::get<MeritFunction>(config.acceptance));

  SolverState state;
  state.config = &config;
  state.evaluator = evaluator.get();
  state.kkt_solver = &kkt_solver;
  state.stats = &stats;
  state.observers = &observers;
  state.deadline = std::chrono::steady_clock::time_point::max();
  state.formulation = &formulation;
  state.hessian_model = hessian_model.get();
  state.step_solver = step_solver.get();
  state.applier = applier.get();
  state.mechanism = mechanism.get();
  state.acceptance = acceptance.get();
  state.Resize();
  Point& at = state.current;
  at.iterate.x = x;
  ASSERT_TRUE(evaluator->EvaluateValues(at.iterate.x, &at.values));
  formulation.Initialize(nullptr, at.values, &at.iterate);
  ASSERT_TRUE(evaluator->EvaluateDerivatives(at.iterate.x));
  at.measures = formulation.Measure(at.iterate, at.values);
  acceptance->Reset(at.measures);

  // The first round of iterations may size work space.
  int until = 12;
  const std::function<bool(SolverState&)> done = [&](SolverState& s) {
    return s.stats->iterations >= until;
  };
  ASSERT_EQ(RunLoop(state, done), LoopStatus::kDone);
  EXPECT_GT(stats.corrections, 0);

  // Again from the start.
  at.iterate.x = x;
  at.iterate.lambda.setZero();
  ASSERT_TRUE(evaluator->EvaluateValues(at.iterate.x, &at.values));
  ASSERT_TRUE(evaluator->EvaluateDerivatives(at.iterate.x));
  at.measures = formulation.Measure(at.iterate, at.values);
  acceptance->Reset(at.measures);
  mechanism->Reset();
  until = 24;
  num_allocations = 0;
  AllowEigenAllocation(false);
  const LoopStatus status = RunLoop(state, done);
  AllowEigenAllocation(true);
  EXPECT_EQ(status, LoopStatus::kDone);
  EXPECT_EQ(num_allocations, 0);
}

TEST(AllocationTest, NewtonIterationsDoNotAllocate) {
  if (!TALWEG_COUNTS_ALLOCATIONS) GTEST_SKIP() << "cannot count allocations";
  ExpectNoAllocation(presets::Newton(), Eigen::Vector2d(0.5, 1.3229));
}

// A cart with bounded force and speed that starts and stops before a wall.
OcpProblem Cart() {
  OcpProblem problem(Eigen::Vector2d(0.0, 0.0));
  for (int k = 0; k <= 20; ++k) {
    StageBuilder builder(Euclidean(2), k < 20 ? 1 : 0);
    if (k < 20) {
      builder.SetDynamics(Autodiff(2, [](auto&& x, auto&& u, auto&& next) {
        next[0] = x[0] + 0.1 * x[1];
        next[1] = x[1] + 0.1 * (u[0] - 0.1 * x[1] * x[1]);
      }));
      builder.SetControlBounds({.lower = -2.0, .upper = 2.0});
      builder.AddResidual("effort", Autodiff(1, [](auto&&, auto&& u, auto&& r) {
                            r[0] = 0.1 * u[0];
                          }));
      builder.AddConstraint(
          "speed",
          Autodiff(1, [](auto&& x, auto&&, auto&& c) { c[0] = x[1] * x[1]; }),
          {.lower = -kInfinity, .upper = 1.0});
    }
    builder.AddResidual("goal", Autodiff(1, [](auto&& x, auto&&, auto&& r) {
                          r[0] = x[0] - 1.0;
                        }));
    problem.AddStage(builder.Build());
  }
  return problem;
}

class ReuseTest : public testing::TestWithParam<SolverConfig (*)()> {};

TEST_P(ReuseTest, LaterSolvesDoNotAllocate) {
  if (!TALWEG_COUNTS_ALLOCATIONS) GTEST_SKIP() << "cannot count allocations";
  OcpProblem problem = Cart();
  SolveResult result;
  result.solution = problem.MakeTrajectory();
  const Trajectory cold = result.solution;
  auto solver = Solver::Create(std::move(problem), GetParam()());
  ASSERT_TRUE(solver.ok()) << solver.status();
  solver->Solve(cold, &result);
  ASSERT_EQ(result.status, SolveStatus::kConverged);

  Eigen::Vector2d state(0.0, 0.0);
  for (int i = 0; i < 5; ++i) {
    num_allocations = 0;
    AllowEigenAllocation(false);
    state[0] += 0.05;
    const bool ok = solver->SetInitialState(state).ok();
    if (i == 3) {
      solver->Solve(cold, &result);
    } else {
      result.solution.ShiftHorizon();
      solver->Solve(result.solution, &result);
    }
    AllowEigenAllocation(true);
    EXPECT_TRUE(ok);
    EXPECT_EQ(result.status, SolveStatus::kConverged);
    EXPECT_GT(result.stats.iterations, 0);
    EXPECT_EQ(num_allocations, 0) << "solve " << i;
  }
}

INSTANTIATE_TEST_SUITE_P(Presets, ReuseTest,
                         testing::Values(presets::InteriorPoint, presets::Ddp,
                                         presets::ProximalAl));

}  // namespace
}  // namespace talweg
