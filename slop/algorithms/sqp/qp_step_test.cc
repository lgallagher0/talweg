// The QP step of large problems, one call at a time.

#include <memory>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "slop/algorithms/sqp/sqp.h"
#include "slop/qp/backends.h"
#include "slop/solver/newton.h"
#include "slop/solver/presets.h"

namespace slop {
namespace {

using Vector = Eigen::VectorXd;

constexpr Index kSize = 301;  // Too large for dense QPs.
constexpr Index kPairs = 60;  // More than the polish may take steps.

// Has the matrices of two different QPs, depending on x_0:
//   min  |d|^2 / 2 - sum(d)      s.t.   d_j <= 0.5,     d_j <= 7
//   min  4 |d|^2 / 2 - sum(d)    s.t.  20 d_j <= 2,  10 d_j <= 7
// for j = 1 to kPairs.
class Varying final : public Nlp {
 public:
  NlpStructure s;
  Varying() {
    s.num_variables = kSize;
    s.x_lower = Vector::Constant(kSize, -100.0);
    s.x_upper = Vector::Constant(kSize, 100.0);
    s.constraints.push_back({.name = "rows",
                             .lower = Vector::Constant(2 * kPairs, -kInfinity),
                             .upper = Vector::Zero(2 * kPairs)});
    s.hessian = DerivativeSource::kAnalytic;
  }
  const NlpStructure& structure() const override { return s; }
  double Objective(const ConstVectorRef& x, VectorRef* g) override {
    if (g != nullptr) g->setConstant(-1.0);
    return -x.sum();
  }
  void Constraints(const ConstVectorRef& x, VectorRef c,
                   MatrixRef* j) override {
    const bool second = x[0] > 0.5;
    for (Index k = 0; k < kPairs; ++k) {
      c[2 * k] = second ? -2.0 : -0.5;
      c[2 * k + 1] = -7.0;
      if (j == nullptr) continue;
      (*j)(2 * k, k + 1) = second ? 20.0 : 1.0;
      (*j)(2 * k + 1, k + 1) = second ? 10.0 : 1.0;
    }
  }
  void LagrangianHessian(const ConstVectorRef& x, double w,
                         const ConstVectorRef&, MatrixRef h) override {
    for (Index j = 0; j < kSize; ++j) h(j, j) = w * (x[0] > 0.5 ? 4.0 : 1.0);
  }
};

class QpStepTest : public ::testing::Test {
 protected:
  void SetUp() override {
    config_ = presets::FilterSqp();
    config_.subproblem =
        QpSolver{.backend = QpBackendType::kPiqp, .equality_step = true};
    evaluator_ = *MakeEvaluator(std::make_unique<Varying>(), {});
    evaluator_->StartSolve();
    const ProblemInfo& info = evaluator_->info();
    formulation_ = std::make_unique<Formulation>(
        &info, AssignTreatments(info, config_),
        std::vector<std::unique_ptr<ConstraintHandler>>());
    kkt_solver_ = MakeReferenceKktSolver();
    KktSystem system;
    system.hessian = &evaluator_->hessian();
    system.jacobian = &evaluator_->derivatives().jacobian;
    system.Reset();
    ASSERT_TRUE(kkt_solver_->Analyze(system).ok());
    hessian_ = MakeHessianModel(config_, *evaluator_);
    step_solver_ = *MakeQpStepSolver(config_, *evaluator_);
    state_.config = &config_;
    state_.evaluator = evaluator_.get();
    state_.kkt_solver = kkt_solver_.get();
    state_.stats = &stats_;
    state_.observers = &observers_;
    state_.ledger = &ledger_;
    state_.formulation = formulation_.get();
    state_.hessian_model = hessian_.get();
    state_.step_solver = step_solver_.get();
    state_.Resize();
  }

  void MoveTo(const Vector& x) {
    Point& at = state_.current;
    at.iterate.x = x;
    ASSERT_TRUE(evaluator_->EvaluateValues(x, &at.values));
    ASSERT_TRUE(evaluator_->EvaluateDerivatives(x));
    ASSERT_EQ(step_solver_->Prepare(state_), StepStatus::kOk);
  }
  Vector StepWithin(double radius) {
    EXPECT_EQ(step_solver_->Compute({.radius = radius}, state_, &state_.step),
              StepStatus::kOk);
    return state_.step.dx;
  }

  SolverConfig config_;
  SolveStats stats_;
  ObserverList observers_;
  TimeLedger ledger_;
  std::unique_ptr<Evaluator> evaluator_;
  std::unique_ptr<Formulation> formulation_;
  std::unique_ptr<KktSolver> kkt_solver_;
  std::unique_ptr<HessianModel> hessian_;
  std::unique_ptr<StepSolver> step_solver_;
  SolverState state_;
};

// At the second point the last active set solves the first QP, so the QP
// solver sees the new matrices only when the radius shrinks. With the old
// matrices, d_j would be 1, where both rows are violated. The polish repairs
// one pair per step.
TEST_F(QpStepTest, QpSolverSeesMatricesItWasNotAskedAbout) {
  MoveTo(Vector::Zero(kSize));
  EXPECT_NEAR(StepWithin(10.0)[1], 0.5, 1e-7);
  MoveTo(Vector::Ones(kSize));
  EXPECT_NEAR(StepWithin(10.0)[1], 0.1, 1e-7);
  Vector sizes = Vector::Constant(kSize, 100.0);
  sizes[0] = 1.0;  // Only d_0 will be limited.
  evaluator_->SetStepSizes(sizes);
  const Vector dx = StepWithin(0.1);
  EXPECT_NEAR(dx[0], 0.1, 1e-7);
  EXPECT_NEAR(dx[1], 0.1, 1e-7);
  EXPECT_NEAR(dx[kPairs], 0.1, 1e-7);
  EXPECT_NEAR(dx[kPairs + 1], 0.25, 1e-7);
}

// An LP solver does not take the Hessian of this model.
TEST_F(QpStepTest, SaysWhyTheQpSolverCouldNotStart) {
  if (!MakeLpBackend().ok()) GTEST_SKIP() << "built without HiGHS";
  config_.subproblem = LpSolver{.equality_step = false};
  step_solver_ = *MakeQpStepSolver(config_, *evaluator_);
  state_.step_solver = step_solver_.get();
  MoveTo(Vector::Zero(kSize));
  EXPECT_EQ(step_solver_->Compute({.radius = 1.0}, state_, &state_.step),
            StepStatus::kFailed);
  EXPECT_THAT(state_.failure, testing::HasSubstr("HiGHS"));
}

}  // namespace
}  // namespace slop
