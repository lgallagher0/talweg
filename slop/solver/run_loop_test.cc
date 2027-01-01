// What the loop and the line search do when no step can be computed, with a
// step solver that fails on demand.

#include <chrono>
#include <functional>
#include <memory>
#include <thread>

#include "gtest/gtest.h"
#include "slop/linalg/kkt_test_util.h"
#include "slop/problem/test_problems_test_util.h"
#include "slop/solver/infeasibility.h"
#include "slop/solver/newton.h"
#include "slop/solver/presets.h"

namespace slop {
namespace {

enum class FailIn { kPrepare, kCompute };

// Proposes dx = (1, 0), until it fails at the call with number `fail_at`.
class FailingStepSolver final : public StepSolver {
 public:
  FailIn where = FailIn::kCompute;
  int fail_at = 0;
  int calls = 0;
  int steps = 0;
  double shift = 0.0;  // The last one asked for.
  bool can_shift = true;

  StepStatus Prepare(SolverState&) override {
    return calls++ == fail_at && where == FailIn::kPrepare ? StepStatus::kFailed
                                                           : StepStatus::kOk;
  }
  StepStatus Compute(const StepRequest& request, SolverState&,
                     Step* step) override {
    shift = request.min_shift;
    if (calls - 1 == fail_at && where == FailIn::kCompute) {
      return StepStatus::kFailed;
    }
    step->dx << 1.0, 0.0;
    step->shift = can_shift ? shift : 0.0;
    ++steps;
    return StepStatus::kOk;
  }
  StepStatus Correct(const ConstVectorRef&, SolverState&, Step*) override {
    return StepStatus::kFailed;
  }
};

// Accepts steps shorter than 1.
class NoFullSteps final : public StepAcceptance {
 public:
  void Reset(const Measures&) override {}
  Verdict Test(const Measures&, const Measures&, const StepModel&,
               double alpha) const override {
    return {.accepted = alpha < 1.0};
  }
};

// Accepts no step without a shift of at least `least`.
class NeedsShift final : public StepAcceptance {
 public:
  explicit NeedsShift(const FailingStepSolver* solver, double least = 1.0)
      : solver_(solver), least_(least) {}
  void Reset(const Measures&) override {}
  Verdict Test(const Measures&, const Measures&, const StepModel&,
               double) const override {
    return {.accepted = solver_->shift >= least_};
  }

 private:
  const FailingStepSolver* solver_;
  double least_;
};

class CountingRelaxation final : public RelaxationMethod {
 public:
  int runs = 0;
  RelaxationStatus Run(SolverState&) override {
    ++runs;
    return RelaxationStatus::kLocallyInfeasible;
  }
};

// Takes long, for many factorizations, and then leaves less time than it took.
class LongRelaxation final : public RelaxationMethod {
 public:
  RelaxationStatus Run(SolverState& state) override {
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    state.stats->qp_iterations += 1000;
    state.trial = state.current;
    state.deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    return RelaxationStatus::kReturned;
  }
};

class RunLoopTest : public ::testing::Test {
 protected:
  LoopStatus Run(const Eigen::Vector2d& x, const LineSearch& options,
                 int iterations) {
    return Run(x, options, iterations, &relaxation_);
  }
  // The constraint of DiskRosenbrock is x0^2 + x1^2 <= 2.
  LoopStatus Run(const Eigen::Vector2d& x, const LineSearch& options,
                 int iterations, RelaxationMethod* relaxation) {
    evaluator_ = *MakeEvaluator(std::make_unique<DiskRosenbrock>(), {});
    evaluator_->StartSolve();
    const ProblemInfo& info = evaluator_->info();
    formulation_ = std::make_unique<Formulation>(
        &info, AssignTreatments(info, config_),
        std::vector<std::unique_ptr<ConstraintHandler>>());
    mechanism_ = MakeLineSearch(options);
    applier_ = MakeLinearStep();
    hessian_model_ = MakeHessianModel(config_, *evaluator_);
    state_.config = &config_;
    state_.evaluator = evaluator_.get();
    state_.stats = &stats_;
    state_.observers = &observers_;
    state_.deadline = std::chrono::steady_clock::time_point::max();
    state_.formulation = formulation_.get();
    state_.hessian_model = hessian_model_.get();
    state_.step_solver = &step_solver_;
    state_.applier = applier_.get();
    state_.mechanism = mechanism_.get();
    state_.acceptance =
        needs_shift_ ? static_cast<StepAcceptance*>(&picky_) : &acceptance_;
    state_.relaxation = needs_shift_ ? nullptr : relaxation;
    state_.Resize();
    Point& at = state_.current;
    at.iterate.x = x;
    EXPECT_TRUE(evaluator_->EvaluateValues(x, &at.values));
    formulation_->Initialize(nullptr, at.values, &at.iterate);
    EXPECT_TRUE(evaluator_->EvaluateDerivatives(x));
    return RunLoop(state_, [&](SolverState& s) {
      return s.stats->iterations >= iterations;
    });
  }

  SolverConfig config_ = presets::Newton();
  std::unique_ptr<Evaluator> evaluator_;
  std::unique_ptr<Formulation> formulation_;
  std::unique_ptr<StepMechanism> mechanism_;
  std::unique_ptr<StepApplier> applier_;
  std::unique_ptr<HessianModel> hessian_model_;
  FailingStepSolver step_solver_;
  NoFullSteps acceptance_;
  NeedsShift picky_{&step_solver_};
  bool needs_shift_ = false;
  CountingRelaxation relaxation_;
  SolveStats stats_;
  ObserverList observers_;
  SolverState state_;
};

// Without a relaxation, a hopeless step is replaced by one with a shift.
TEST_F(RunLoopTest, HopelessStepsAreComputedAgainWithAShift) {
  needs_shift_ = true;
  step_solver_.fail_at = -5;
  EXPECT_EQ(Run(Eigen::Vector2d::Zero(), {}, 1), LoopStatus::kDone);
  EXPECT_DOUBLE_EQ(state_.current.iterate.x[0], 1.0);
  EXPECT_GE(step_solver_.shift, 1.0);
}

// With NoConvexification, a step asked for with a shift is the same as before.
TEST_F(RunLoopTest, HopelessStepsAreNotRepeatedIfTheStepSolverCannotShift) {
  needs_shift_ = true;
  step_solver_.can_shift = false;
  step_solver_.fail_at = -5;
  picky_ = NeedsShift(&step_solver_, kInfinity);
  EXPECT_EQ(Run(Eigen::Vector2d::Zero(), {}, 1), LoopStatus::kFailed);
  EXPECT_LE(step_solver_.steps, 2);
}

TEST_F(RunLoopTest, FailuresGoToTheRelaxationAtInfeasiblePointsOnly) {
  for (const FailIn where : {FailIn::kPrepare, FailIn::kCompute}) {
    step_solver_ = FailingStepSolver();
    step_solver_.where = where;
    relaxation_.runs = 0;
    EXPECT_EQ(Run(Eigen::Vector2d(3.0, 0.0), {}, 5),
              LoopStatus::kLocallyInfeasible);
    EXPECT_EQ(relaxation_.runs, 1);
    step_solver_.calls = 0;
    EXPECT_EQ(Run(Eigen::Vector2d::Zero(), {}, 5), LoopStatus::kFailed);
    EXPECT_EQ(relaxation_.runs, 1);
  }
}

// One factorization fits into the time left, though another relaxation may not.
TEST_F(RunLoopTest, GoesOnAfterARelaxationLongerThanTheTimeLeft) {
  LongRelaxation relaxation;
  EXPECT_EQ(Run(Eigen::Vector2d(3.0, 0.0), {}, 2, &relaxation),
            LoopStatus::kDone);
}

TEST_F(RunLoopTest, FindsNoFeasiblePointAfterTheDeadline) {
  (void)Run(Eigen::Vector2d(3.0, 0.0), {}, 0);
  LateKktSolver solver(&state_.deadline);
  state_.kkt_solver = &solver;
  Point point = state_.current;
  EXPECT_FALSE(InfeasibilityTest(&state_).FindFeasiblePoint(&point));
  EXPECT_EQ(solver.num_factorizations(), 1);
}

}  // namespace
}  // namespace slop
