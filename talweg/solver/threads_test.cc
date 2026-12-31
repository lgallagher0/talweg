// Solves on several threads must equal those on one, bit by bit.

#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "gtest/gtest.h"
#include "talweg/problem/ocp_problem.h"
#include "talweg/problem/stage.h"
#include "talweg/solver/presets.h"
#include "talweg/solver/solver.h"

namespace talweg {
namespace {

struct Behavior {
  // How stages 7 and 11 fail, after nine calls.
  bool throws = false;
  bool undefined = false;
  std::atomic<int> workers = 0;  // Calls that were not on the main thread.
  // Late calls wait, once, until a second thread is inside too, however slowly
  // it wakes up. So `met` proves that stages ran at the same time.
  bool wait = false;
  std::atomic<int> inside = 0;
  std::atomic<bool> met = false;
  std::thread::id main = std::this_thread::get_id();
};

// A pendulum whose dynamics take long enough to be worth a thread.
class SlowPendulum final : public Stage {
 public:
  SlowPendulum(std::shared_ptr<Behavior> behavior, bool last)
      : behavior_(std::move(behavior)) {
    structure_.state = Euclidean(2);
    if (!last) {
      structure_.next_state = Euclidean(2);
      structure_.num_controls = 1;
      structure_.u_lower = Eigen::VectorXd::Constant(1, -6.0);
      structure_.u_upper = Eigen::VectorXd::Constant(1, 6.0);
    }
    structure_.residuals = {{.name = "all", .size = last ? 2 : 1, .loss = {}}};
    structure_.dynamics_hessian = DerivativeSource::kAnalytic;
    structure_.constraint_hessian = DerivativeSource::kAnalytic;
  }
  const StageStructure& structure() const override { return structure_; }

  void Residuals(const StagePoint& at, VectorRef r, MatrixRef* j) override {
    if (at.u.size() > 0) {
      r[0] = 0.2 * at.u[0];
      if (j != nullptr) (*j)(0, 2) = 0.2;
      return;
    }
    r[0] = 5.0 * (at.x[0] - 2.5);
    r[1] = at.x[1];
    if (j != nullptr) {
      (*j)(0, 0) = 5.0;
      (*j)(1, 1) = 1.0;
    }
  }

  void Dynamics(const StagePoint& at, VectorRef next, MatrixRef* j) override {
    Burn();
    if (std::this_thread::get_id() != behavior_->main) ++behavior_->workers;
    ++calls_;
    if (behavior_->wait && calls_ > 9 && !behavior_->met) Meet();
    const bool strange = (at.index == 7 || at.index == 11) && calls_ > 9;
    if (strange && behavior_->throws) {
      throw std::runtime_error("stage " + std::to_string(at.index));
    }
    next[1] = at.x[1] + kStep * (at.u[0] - 5.0 * std::sin(at.x[0]));
    next[0] = at.x[0] + kStep * next[1];
    if (strange && behavior_->undefined) next[0] = std::nan("");
    if (j == nullptr) return;
    (*j)(1, 0) = -5.0 * kStep * std::cos(at.x[0]);
    (*j)(1, 1) = 1.0;
    (*j)(1, 2) = kStep;
    for (int c = 0; c < 3; ++c) (*j)(0, c) = (c == 0) + kStep * (*j)(1, c);
  }

  void LagrangianHessian(const StagePoint& at, const StageMultipliers& weights,
                         MatrixRef hessian) override {
    hessian.dense().setZero();
    if (weights.dynamics.size() == 0) return;
    Burn();
    hessian(0, 0) = (weights.dynamics[1] + kStep * weights.dynamics[0]) * 5.0 *
                    kStep * std::sin(at.x[0]);
  }

  std::unique_ptr<Stage> Clone() const override {
    return std::make_unique<SlowPendulum>(*this);
  }

 private:
  static constexpr double kStep = 0.05;
  void Meet() {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(20);
    if (++behavior_->inside > 1) behavior_->met = true;
    while (!behavior_->met && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    --behavior_->inside;
  }
  static void Burn() {
    const auto end =
        std::chrono::steady_clock::now() + std::chrono::microseconds(20);
    while (std::chrono::steady_clock::now() < end) {
    }
  }

  StageStructure structure_;
  std::shared_ptr<Behavior> behavior_;
  int calls_ = 0;
};

SolveResult SolveWith(SolverConfig config, int threads,
                      const std::shared_ptr<Behavior>& behavior) {
  config.threads = threads;
  OcpProblem problem(Eigen::Vector2d(0.1, 0.0));
  problem.AddStages(SlowPendulum(behavior, false), 30);
  problem.AddStages(SlowPendulum(behavior, true), 1);
  const Trajectory guess = problem.MakeTrajectory();
  auto solver = Solver::Create(std::move(problem), config);
  EXPECT_TRUE(solver.ok()) << solver.status();
  return solver->Solve(guess);
}

TEST(ThreadsTest, EveryNumberGivesTheSameBits) {
  for (const SolverConfig& config :
       {presets::InteriorPoint(), presets::ProximalAl(), presets::Ddp()}) {
    for (const bool undefined : {false, true}) {
      auto behavior = std::make_shared<Behavior>();
      behavior->undefined = undefined;
      const SolveResult one = SolveWith(config, 1, behavior);
      EXPECT_EQ(behavior->workers, 0);
      if (!undefined) EXPECT_EQ(one.status, SolveStatus::kConverged);
      for (const int threads : {2, 4}) {
        behavior = std::make_shared<Behavior>();
        behavior->undefined = undefined;
        behavior->wait = true;
        const SolveResult many = SolveWith(config, threads, behavior);
        EXPECT_TRUE(behavior->met);
        EXPECT_EQ(many.status, one.status);
        EXPECT_EQ(many.solution.x, one.solution.x);
        EXPECT_EQ(many.solution.lambda, one.solution.lambda);
        EXPECT_EQ(many.solution.z, one.solution.z);
        EXPECT_EQ(many.objective, one.objective);
        EXPECT_EQ(many.stats.iterations, one.stats.iterations);
        EXPECT_EQ(many.stats.evaluations.constraints,
                  one.stats.evaluations.constraints);
      }
    }
  }
}

TEST(ThreadsTest, TheFirstStageThatThrowsWins) {
  for (const int threads : {1, 2, 4}) {
    auto behavior = std::make_shared<Behavior>();
    behavior->throws = true;
    try {
      SolveWith(presets::InteriorPoint(), threads, behavior);
      FAIL();
    } catch (const std::runtime_error& error) {
      EXPECT_STREQ(error.what(), "stage 7");
    }
  }
}

}  // namespace
}  // namespace talweg
