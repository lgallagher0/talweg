// Runs small interior-point and augmented Lagrangian methods through the
// internal interfaces, with the reference KKT solver. They show that the
// equations in constraint_handler.h, iterate.h and kkt.h fit together, and how
// a handler is written.

#include "talweg/solver/formulation.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "talweg/problem/test_problems_test_util.h"
#include "talweg/solver/config_test_util.h"
#include "talweg/solver/presets.h"
#include "talweg/solver/strategies.h"

namespace talweg {
namespace {

class ToyBarrier final : public ConstraintHandler {
 public:
  ToyBarrier(const ProblemInfo& info, const std::vector<RowTreatment>& rows)
      : info_(info), rows_(rows) {}

  double mu = 0.1;

  void PreparePoint(const Trajectory*, Iterate* it) override {
    for (Index j = 0; j < info_.num_steps; ++j) {
      if (info_.fixed[j] || info_.point_of_step[j] < 0) continue;
      double& x = it->x[info_.point_of_step[j]];
      x = Inside(x, info_.lower[j], info_.upper[j]);
    }
  }

  void Initialize(const Trajectory*, const Values& values,
                  Iterate* it) override {
    for (Index j = 0; j < info_.num_steps; ++j) {
      if (HasLower(j)) it->z_lower[j] = mu / Below(*it, j);
      if (HasUpper(j)) it->z_upper[j] = mu / Above(*it, j);
    }
    for (Index i = 0; i < info_.num_rows; ++i) {
      if (rows_[i].barrier) {
        double& s = it->slack[i];
        s = Inside(values.rows[i], info_.row_lower[i], info_.row_upper[i]);
        if (info_.row_has_lower(i)) {
          it->slack_z_lower[i] = mu / (s - info_.row_lower[i]);
        }
        if (info_.row_has_upper(i)) {
          it->slack_z_upper[i] = mu / (info_.row_upper[i] - s);
        }
      }
      if (rows_[i].elastic) {
        it->above[i] = it->below[i] = 1.0;
        it->above_z[i] = it->below_z[i] = mu;
      }
    }
  }

  void AddMeasures(const Iterate& it, const Values&,
                   Measures* measures) const override {
    double logs = 0.0;
    for (Index j = 0; j < info_.num_steps; ++j) {
      if (HasLower(j)) logs += std::log(Below(it, j));
      if (HasUpper(j)) logs += std::log(Above(it, j));
    }
    for (Index i = 0; i < info_.num_rows; ++i) {
      if (rows_[i].barrier) {
        if (info_.row_has_lower(i)) {
          logs += std::log(it.slack[i] - info_.row_lower[i]);
        }
        if (info_.row_has_upper(i)) {
          logs += std::log(info_.row_upper[i] - it.slack[i]);
        }
      }
      if (rows_[i].elastic) {
        logs += std::log(it.above[i]) + std::log(it.below[i]);
        measures->objective += rows_[i].weight * (it.above[i] + it.below[i]);
      }
    }
    measures->objective -= mu * logs;
  }

  void AddKkt(const Iterate& it, const Values&, KktSystem* system,
              VectorRef rhs) const override {
    const Index n = info_.num_steps;
    for (Index j = 0; j < n; ++j) {
      if (HasLower(j)) {
        rhs[j] += mu / Below(it, j);
        if (system) system->diagonal[j] += it.z_lower[j] / Below(it, j);
      }
      if (HasUpper(j)) {
        rhs[j] -= mu / Above(it, j);
        if (system) system->diagonal[j] += it.z_upper[j] / Above(it, j);
      }
    }
    for (Index i = 0; i < info_.num_rows; ++i) {
      double d = 0.0;
      if (rows_[i].barrier) {
        const Slack s = SlackTerms(it, i);
        d += 1.0 / s.sigma;
        rhs[n + i] += (it.lambda[i] - s.gradient) / s.sigma;
      }
      if (rows_[i].elastic) {
        const Elastics e = ElasticTerms(it, i);
        d += 1.0 / e.sigma_above + 1.0 / e.sigma_below;
        rhs[n + i] += -e.gradient_above / e.sigma_above +
                      e.gradient_below / e.sigma_below;
      }
      if (system && d > 0.0) {
        system->kinds[i] = RowKind::kRegularized;
        system->d[i] += d;
      }
    }
  }

  void CompleteStep(const Iterate& it, const Values&,
                    Step* step) const override {
    // One variable `gap` > 0 with multiplier z, moving by d_gap.
    const auto pair = [&](double gap, double z, double d_gap, double* dz) {
      *dz = mu / gap - z - z / gap * d_gap;
      step->model.linear -= mu / gap * d_gap;
      step->model.quadratic += z / gap * d_gap * d_gap;
      if (d_gap < 0.0) {
        step->max_primal = std::min(step->max_primal, -0.99 * gap / d_gap);
      }
      if (*dz < 0.0) step->max_dual = std::min(step->max_dual, -0.99 * z / *dz);
    };
    for (Index j = 0; j < info_.num_steps; ++j) {
      const double dx = step->dx[j];
      if (HasLower(j)) {
        pair(Below(it, j), it.z_lower[j], dx, &step->z_lower[j]);
      }
      if (HasUpper(j)) {
        pair(Above(it, j), it.z_upper[j], -dx, &step->z_upper[j]);
      }
    }
    for (Index i = 0; i < info_.num_rows; ++i) {
      if (rows_[i].barrier) {
        const Slack s = SlackTerms(it, i);
        const double ds =
            (step->lambda[i] + it.lambda[i] - s.gradient) / s.sigma;
        step->slack[i] = ds;
        if (info_.row_has_lower(i)) {
          pair(it.slack[i] - info_.row_lower[i], it.slack_z_lower[i], ds,
               &step->slack_z_lower[i]);
        }
        if (info_.row_has_upper(i)) {
          pair(info_.row_upper[i] - it.slack[i], it.slack_z_upper[i], -ds,
               &step->slack_z_upper[i]);
        }
      }
      if (rows_[i].elastic) {
        const Elastics e = ElasticTerms(it, i);
        const double up = (step->lambda[i] - e.gradient_above) / e.sigma_above;
        const double down =
            (-step->lambda[i] - e.gradient_below) / e.sigma_below;
        step->above[i] = up;
        step->below[i] = down;
        step->model.linear += rows_[i].weight * (up + down);
        pair(it.above[i], it.above_z[i], up, &step->above_z[i]);
        pair(it.below[i], it.below_z[i], down, &step->below_z[i]);
      }
    }
  }

 private:
  // The slack's Hessian, and the gradient of its barrier.
  struct Slack {
    double sigma = 0.0;
    double gradient = 0.0;
  };
  Slack SlackTerms(const Iterate& it, Index i) const {
    Slack s;
    if (info_.row_has_lower(i)) {
      const double gap = it.slack[i] - info_.row_lower[i];
      s.sigma += it.slack_z_lower[i] / gap;
      s.gradient -= mu / gap;
    }
    if (info_.row_has_upper(i)) {
      const double gap = info_.row_upper[i] - it.slack[i];
      s.sigma += it.slack_z_upper[i] / gap;
      s.gradient += mu / gap;
    }
    return s;
  }

  // Gradients of the inner Lagrangian, with the barrier for z.
  struct Elastics {
    double sigma_above, gradient_above, sigma_below, gradient_below;
  };
  Elastics ElasticTerms(const Iterate& it, Index i) const {
    const double w = rows_[i].weight;
    return {it.above_z[i] / it.above[i], w - it.lambda[i] - mu / it.above[i],
            it.below_z[i] / it.below[i], w + it.lambda[i] - mu / it.below[i]};
  }

  static double Inside(double v, double lower, double upper) {
    const double push = std::min(1e-2, 0.25 * (upper - lower));
    return std::clamp(v, lower + push, upper - push);
  }
  bool HasLower(Index j) const { return !info_.fixed[j] && info_.has_lower(j); }
  bool HasUpper(Index j) const { return !info_.fixed[j] && info_.has_upper(j); }
  double Below(const Iterate& it, Index j) const {
    return it.x[info_.point_of_step[j]] - info_.lower[j];
  }
  double Above(const Iterate& it, Index j) const {
    return info_.upper[j] - it.x[info_.point_of_step[j]];
  }

  const ProblemInfo& info_;
  const std::vector<RowTreatment>& rows_;
};

class ToyAugmentedLagrangian final : public ConstraintHandler {
 public:
  ToyAugmentedLagrangian(const ProblemInfo& info,
                         const std::vector<RowTreatment>& rows, bool bounds)
      : info_(info), rows_(rows), bounds_(bounds) {}

  double rho = 10.0;
  Eigen::VectorXd lambda_e;
  Eigen::VectorXd z_e;

  void Initialize(const Trajectory*, const Values&, Iterate*) override {
    lambda_e = Eigen::VectorXd::Zero(info_.num_rows);
    z_e = Eigen::VectorXd::Zero(info_.num_steps);
  }

  void UpdateSlacks(const Values& values, Iterate* it) const override {
    for (Index i = 0; i < info_.num_rows; ++i) {
      if (Mine(i) && !rows_[i].barrier &&
          info_.row_type[i] == RowType::kInequality) {
        it->slack[i] = std::clamp(values.rows[i] + lambda_e[i] / Rho(i),
                                  info_.row_lower[i], info_.row_upper[i]);
      }
    }
  }

  void SetHessianWeights(const Iterate& it, const Values& values,
                         VectorRef weights) const override {
    for (Index i = 0; i < info_.num_rows; ++i) {
      if (Mine(i)) weights[i] = Shifted(it, values, i);
    }
  }

  void AddMeasures(const Iterate& it, const Values& values,
                   Measures* measures) const override {
    for (Index i = 0; i < info_.num_rows; ++i) {
      if (!Mine(i)) continue;
      const double m = Shifted(it, values, i);
      measures->objective += 0.5 * m * m / Rho(i);
    }
    for (Index j = 0; bounds_ && j < info_.num_steps; ++j) {
      const double m = BoundMultiplier(it, j);
      measures->objective += 0.5 * m * m / rho;
    }
  }

  void AddKkt(const Iterate& it, const Values& values, KktSystem* system,
              VectorRef rhs) const override {
    const Index n = info_.num_steps;
    for (Index i = 0; i < info_.num_rows; ++i) {
      if (!Mine(i)) continue;
      if (IsActive(it, values, i)) {
        rhs[n + i] += (it.lambda[i] - lambda_e[i]) / Rho(i);
        if (system == nullptr) continue;
        system->d[i] += 1.0 / Rho(i);
        if (system->kinds[i] == RowKind::kExact) {
          system->kinds[i] = RowKind::kRegularized;
        }
      } else {
        rhs[n + i] = -it.lambda[i];
        if (system) system->kinds[i] = RowKind::kInactive;
      }
    }
    for (Index j = 0; bounds_ && j < n; ++j) {
      const double m = BoundMultiplier(it, j);
      rhs[j] -= m;
      if (system && m != 0.0) system->diagonal[j] += rho;
    }
  }

  void CompleteStep(const Iterate& it, const Values& values,
                    Step* step) const override {
    for (Index i = 0; i < info_.num_rows; ++i) {
      if (!Mine(i) || !IsActive(it, values, i)) continue;
      // Slack and elastics are zero where they do not move.
      const double dr = step->jacobian_dx[i] - step->slack[i] - step->above[i] +
                        step->below[i];
      step->model.linear += Shifted(it, values, i) * dr;
      step->model.quadratic += Rho(i) * dr * dr;
    }
    for (Index j = 0; bounds_ && j < info_.num_steps; ++j) {
      const double m = BoundMultiplier(it, j);
      const double after = m == 0.0 ? 0.0 : m + rho * step->dx[j];
      step->z_upper[j] = std::max(after, 0.0) - it.z_upper[j];
      step->z_lower[j] = std::max(-after, 0.0) - it.z_lower[j];
      step->model.linear += m * step->dx[j];
      if (m != 0.0) step->model.quadratic += rho * step->dx[j] * step->dx[j];
    }
  }

  bool Update(const ConstVectorRef&, const Values& values,
              Iterate* it) override {
    for (Index i = 0; i < info_.num_rows; ++i) {
      if (Mine(i) && rows_[i].fixed_penalty == 0.0) {
        lambda_e[i] = Shifted(*it, values, i);
      }
    }
    for (Index j = 0; bounds_ && j < info_.num_steps; ++j) {
      z_e[j] = BoundMultiplier(*it, j);
    }
    return true;
  }

 private:
  bool Mine(Index i) const {
    return rows_[i].method == RowMethod::kAugmentedLagrangian;
  }
  double Rho(Index i) const {
    return rows_[i].fixed_penalty > 0.0 ? rows_[i].fixed_penalty : rho;
  }
  double Shifted(const Iterate& it, const Values& values, Index i) const {
    return Rho(i) * it.Residual(values, i) + lambda_e[i];
  }
  bool IsActive(const Iterate& it, const Values& values, Index i) const {
    return rows_[i].barrier || info_.row_type[i] == RowType::kEquality ||
           Shifted(it, values, i) != 0.0;
  }
  // Of the variable bounds. Zero if none is active.
  double BoundMultiplier(const Iterate& it, Index j) const {
    const double v = it.x[info_.point_of_step[j]] + z_e[j] / rho;
    return rho * (v - std::clamp(v, info_.lower[j], info_.upper[j]));
  }

  const ProblemInfo& info_;
  const std::vector<RowTreatment>& rows_;
  bool bounds_;
};

class ToyLinearStep final : public StepApplier {
 public:
  bool Apply(const Point& current, const Step& step, double primal, double dual,
             Evaluator& evaluator, Iterate* trial) override {
    const Iterate& at = current.iterate;
    evaluator.Integrate(at.x, primal * step.dx, trial->x);
    trial->slack = at.slack + primal * step.slack;
    trial->above = at.above + primal * step.above;
    trial->below = at.below + primal * step.below;
    trial->lambda = at.lambda + primal * step.lambda;
    trial->slack_z_lower = at.slack_z_lower + dual * step.slack_z_lower;
    trial->slack_z_upper = at.slack_z_upper + dual * step.slack_z_upper;
    trial->above_z = at.above_z + dual * step.above_z;
    trial->below_z = at.below_z + dual * step.below_z;
    trial->z_lower = at.z_lower + dual * step.z_lower;
    trial->z_upper = at.z_upper + dual * step.z_upper;
    return true;
  }
};

class FormulationTest : public ::testing::Test {
 protected:
  void Start(std::unique_ptr<Nlp> problem, const SolverConfig& config,
             const Eigen::VectorXd& x) {
    evaluator_ = *MakeEvaluator(std::move(problem), {});
    evaluator_->StartSolve();
    const ProblemInfo& info = evaluator_->info();
    treatments_ = AssignTreatments(info, config);
    std::vector<std::unique_ptr<ConstraintHandler>> handlers;
    if (std::holds_alternative<Barrier>(config.inequalities)) {
      auto barrier = std::make_unique<ToyBarrier>(info, treatments_);
      barrier_ = barrier.get();
      handlers.push_back(std::move(barrier));
    }
    const bool bounds =
        std::holds_alternative<AugmentedLagrangian>(config.inequalities);
    auto penalty =
        std::make_unique<ToyAugmentedLagrangian>(info, treatments_, bounds);
    penalty_ = penalty.get();
    handlers.push_back(std::move(penalty));
    formulation_ =
        std::make_unique<Formulation>(&info, treatments_, std::move(handlers));
    state_.evaluator = evaluator_.get();
    state_.formulation = formulation_.get();
    state_.applier = &applier_;
    state_.Resize();

    Point& point = state_.current;
    point.iterate.x = x;
    formulation_->PreparePoint(nullptr, &point.iterate);
    ASSERT_TRUE(evaluator_->EvaluateValues(point.iterate.x, &point.values));
    formulation_->Initialize(nullptr, point.values, &point.iterate);
    Remeasure();
    ASSERT_TRUE(evaluator_->EvaluateDerivatives(point.iterate.x));
  }

  void Remeasure() {
    Point& point = state_.current;
    formulation_->UpdateSlacks(point.values, &point.iterate);
    point.measures = formulation_->Measure(point.iterate, point.values);
  }

  // What a KKT step solver does, without logs and dual regularization.
  void ComputeStep() {
    const Point& at = state_.current;
    const Index n = evaluator_->info().num_steps;
    system_.hessian = &evaluator_->hessian();
    system_.jacobian = &evaluator_->derivatives().jacobian;
    Eigen::VectorXd rhs(system_.num_steps() + system_.num_rows());
    formulation_->BuildKkt(at.iterate, at.values, evaluator_->derivatives(),
                           &system_, rhs);
    Eigen::VectorXd weights(system_.num_rows());
    formulation_->HessianWeights(at.iterate, at.values, weights);
    ASSERT_TRUE(evaluator_->EvaluateHessian(
        {.objective = formulation_->objective_weight()}, weights));
    double shift = 0.0;
    while (solver_->Factor(system_).status != FactorStatus::kOk) {
      const double next = shift == 0.0 ? 1e-4 : 8.0 * shift;
      system_.diagonal.array() += next - shift;
      shift = next;
      ASSERT_LT(shift, 1e10);
    }
    Eigen::MatrixXd solution(rhs.size(), 1);
    EXPECT_TRUE(solver_->Solve(rhs, solution).accurate);
    state_.step.dx = solution.col(0).head(n);
    state_.step.lambda = solution.col(0).tail(system_.num_rows());
    formulation_->CompleteStep(at.iterate, at.values, evaluator_->derivatives(),
                               {.matrix = system_.hessian}, &state_.step);
  }

  bool SufficientDecrease(double alpha) const {
    const double before = state_.current.measures.objective;
    return state_.trial.measures.objective <=
           before + 1e-4 * alpha * state_.step.model.linear +
               1e-12 * (1.0 + std::abs(before));
  }

  // Newton's method on the inner problem. Backtracking needs a phi that says
  // it all, without exact rows.
  void SolveInner(int iterations, bool backtrack = false) {
    for (int i = 0; i < iterations; ++i) {
      ComputeStep();
      if (state_.step.dx.norm() < 1e-11) return;
      double alpha = state_.step.max_primal;
      ASSERT_TRUE(
          EvaluateTrial(state_, state_.step, alpha, state_.step.max_dual));
      while (backtrack && !SufficientDecrease(alpha)) {
        alpha *= 0.5;
        ASSERT_GT(alpha, 1e-12);
        ASSERT_TRUE(
            EvaluateTrial(state_, state_.step, alpha, state_.step.max_dual));
      }
      std::swap(state_.current, state_.trial);
      ASSERT_TRUE(evaluator_->EvaluateDerivatives(state_.current.iterate.x));
    }
  }

  void SolveBarrier() {
    for (barrier_->mu = 0.1; barrier_->mu > 1e-9; barrier_->mu *= 0.2) {
      SolveInner(12);
      formulation_->LagrangianGradient(state_.current.iterate,
                                       evaluator_->derivatives(),
                                       state_.lagrangian_gradient);
      formulation_->Update(state_.lagrangian_gradient, state_.current.values,
                           &state_.current.iterate);
      Remeasure();
    }
  }

  void ExpectStationary() {
    formulation_->LagrangianGradient(state_.current.iterate,
                                     evaluator_->derivatives(),
                                     state_.lagrangian_gradient);
    EXPECT_LT(state_.lagrangian_gradient.lpNorm<Eigen::Infinity>(), 1e-6);
  }

  void ExpectSolvesHs071() {
    const Iterate& it = state_.current.iterate;
    EXPECT_NEAR(state_.current.values.objective, 17.0140173, 1e-5);
    EXPECT_NEAR(state_.current.values.rows[1], 40.0, 1e-6);
    ExpectStationary();
    // Signs: both lower bounds are active, so their multipliers are negative.
    EXPECT_NEAR(it.lambda[0], -0.5523, 1e-3);
    EXPECT_NEAR(it.lambda[1], 0.1615, 1e-3);
    EXPECT_NEAR(it.z_upper[0] - it.z_lower[0], -1.0879, 1e-3);
  }

  std::unique_ptr<Evaluator> evaluator_;
  std::vector<RowTreatment> treatments_;
  std::unique_ptr<Formulation> formulation_;
  ToyBarrier* barrier_ = nullptr;
  ToyAugmentedLagrangian* penalty_ = nullptr;
  ToyLinearStep applier_;
  std::unique_ptr<KktSolver> solver_ = MakeReferenceKktSolver();
  KktSystem system_;
  SolverState state_;
};

const Eigen::Vector4d kHs071Start(1.0, 5.0, 5.0, 1.0);

TEST_F(FormulationTest, InteriorPoint) {
  Start(std::make_unique<Hs071>(), presets::InteriorPoint(), kHs071Start);
  SolveBarrier();
  ExpectSolvesHs071();
}

TEST_F(FormulationTest, PenalizedInteriorPoint) {
  Start(std::make_unique<Hs071>(), PenalizedInteriorPoint(), kHs071Start);
  EXPECT_EQ(state_.current.measures.infeasibility, 0.0);
  SolveBarrier();
  ExpectSolvesHs071();
}

TEST_F(FormulationTest, AugmentedLagrangian) {
  Start(std::make_unique<Hs071>(), presets::LevenbergMarquardt(), kHs071Start);
  for (int outer = 0; outer < 40; ++outer) {
    SolveInner(20, /*backtrack=*/true);
    formulation_->Update(state_.lagrangian_gradient, state_.current.values,
                         &state_.current.iterate);
    Remeasure();
  }
  ExpectSolvesHs071();
}

// The penalty is smaller than the multiplier of the hard constraint, so the
// solution violates it, with the multiplier at its limit.
TEST_F(FormulationTest, SoftL1RowWithABarrier) {
  auto problem = std::make_unique<Hs071>();
  problem->mutable_structure().constraints[0].soft = L1Penalty{.weight = 0.4};
  Start(std::move(problem), presets::InteriorPoint(), kHs071Start);
  SolveBarrier();
  const Iterate& it = state_.current.iterate;
  EXPECT_LT(state_.current.values.rows[0], 24.9);
  EXPECT_NEAR(it.lambda[0], -0.4, 1e-6);
  EXPECT_NEAR(it.below[0], 25.0 - state_.current.values.rows[0], 1e-6);
  ExpectStationary();
}

TEST_F(FormulationTest, SoftL2RowWithABarrier) {
  auto problem = std::make_unique<Hs071>();
  problem->mutable_structure().constraints[0].soft = L2Penalty{.weight = 2.0};
  Start(std::move(problem), presets::InteriorPoint(), kHs071Start);
  SolveBarrier();
  EXPECT_NEAR(state_.current.iterate.lambda[0],
              2.0 * (state_.current.values.rows[0] - 25.0), 1e-6);
  EXPECT_LT(state_.current.iterate.lambda[0], -0.1);
  ExpectStationary();
}

TEST_F(FormulationTest, FixedVariablesArePinned) {
  auto problem = std::make_unique<Hs071>();
  problem->mutable_structure().x_lower[3] = 1.5;
  problem->mutable_structure().x_upper[3] = 1.5;
  Start(std::move(problem), presets::InteriorPoint(), kHs071Start);
  SolveBarrier();
  EXPECT_EQ(state_.current.iterate.x[3], 1.5);
  EXPECT_NEAR(state_.current.values.rows[1], 40.0, 1e-6);
  formulation_->LagrangianGradient(state_.current.iterate,
                                   evaluator_->derivatives(),
                                   state_.lagrangian_gradient);
  EXPECT_LT(state_.lagrangian_gradient.head(3).norm(), 1e-6);
}

// model.linear is the directional derivative of phi, for every method, and
// Newton steps satisfy the linearized rows.
TEST_F(FormulationTest, StepModelMatchesTheMeasures) {
  for (const SolverConfig& config :
       {presets::InteriorPoint(), PenalizedInteriorPoint(),
        presets::LevenbergMarquardt()}) {
    for (const Penalty& soft :
         {Penalty(L1Penalty{.weight = 3.0}), Penalty(L2Penalty{})}) {
      if (std::holds_alternative<L1Penalty>(soft) &&
          !std::holds_alternative<Barrier>(config.inequalities)) {
        continue;  // The toy method has no multiplier limit.
      }
      auto problem = std::make_unique<Hs071>();
      problem->mutable_structure().constraints[0].soft = soft;
      Start(std::move(problem), config, Eigen::Vector4d(1.5, 4.0, 2.0, 1.2));
      ComputeStep();
      const double alpha = 1e-6 * state_.step.max_primal;
      ASSERT_TRUE(EvaluateTrial(state_, state_.step, alpha, alpha));
      const double change =
          state_.trial.measures.objective - state_.current.measures.objective;
      EXPECT_NEAR(change / alpha, state_.step.model.linear,
                  1e-3 * (1.0 + std::abs(state_.step.model.linear)));
      EXPECT_NEAR(state_.step.model.infeasibility, 0.0, 1e-8);
    }
  }
}

TEST_F(FormulationTest, SecondOrderCorrectionCutsTheInfeasibility) {
  Start(std::make_unique<Hs071>(), presets::InteriorPoint(), kHs071Start);
  SolveInner(3);
  // A long step along which the constraints curve.
  state_.current.iterate.x[1] += 0.3;
  Point& at = state_.current;
  ASSERT_TRUE(evaluator_->EvaluateValues(at.iterate.x, &at.values));
  Remeasure();
  ASSERT_TRUE(evaluator_->EvaluateDerivatives(at.iterate.x));
  ComputeStep();
  const double alpha = state_.step.max_primal;
  ASSERT_TRUE(EvaluateTrial(state_, state_.step, alpha, alpha));
  const double before = state_.trial.measures.infeasibility;

  Values rows = at.values;
  rows.rows = state_.trial.values.rows - alpha * state_.step.jacobian_dx;
  Eigen::VectorXd rhs(6);
  formulation_->BuildKkt(at.iterate, rows, evaluator_->derivatives(), nullptr,
                         rhs);
  Eigen::MatrixXd solution(6, 1);
  solver_->Solve(rhs, solution);  // The factors are still those of the step.
  state_.step.dx = solution.col(0).head(4);
  state_.step.lambda = solution.col(0).tail(2);
  formulation_->CompleteStep(at.iterate, rows, evaluator_->derivatives(), {},
                             &state_.step);
  ASSERT_TRUE(EvaluateTrial(state_, state_.step, state_.step.max_primal,
                            state_.step.max_dual));
  EXPECT_LT(state_.trial.measures.infeasibility, 0.2 * before);
}

// SQP compares violations, with projected slacks.
TEST_F(FormulationTest, ExactInequalitiesMeasureTheViolation) {
  Start(std::make_unique<Hs071>(), presets::FilterSqp(),
        Eigen::Vector4d(1.0, 2.0, 3.0, 1.0));
  // Product 6 instead of at least 25; sphere 15 instead of 40.
  EXPECT_DOUBLE_EQ(state_.current.measures.infeasibility, 19.0 + 25.0);
  EXPECT_DOUBLE_EQ(state_.current.iterate.slack[0], 25.0);
  state_.step.dx << 0.0, 10.0, 0.0, 0.0;
  state_.step.lambda.setZero();
  formulation_->CompleteStep(state_.current.iterate, state_.current.values,
                             evaluator_->derivatives(), {}, &state_.step);
  // Product 6 + 30 is allowed; sphere 15 + 40 is off by 15.
  EXPECT_DOUBLE_EQ(state_.step.model.infeasibility, 15.0);
}

TEST(AssignTreatmentsTest, FollowsTheTable) {
  auto problem = std::make_unique<Hs071>();
  problem->mutable_structure().constraints[0].soft = L1Penalty{.weight = 5.0};
  auto evaluator = *MakeEvaluator(std::move(problem), {});
  const Eigen::Vector2d scales(0.5, 1.0);
  evaluator->SetScaling(0.1, scales);
  const ProblemInfo& info = evaluator->info();

  auto rows = AssignTreatments(info, presets::InteriorPoint());
  EXPECT_TRUE(rows[0].barrier);
  EXPECT_TRUE(rows[0].elastic);
  EXPECT_DOUBLE_EQ(rows[0].weight, 1.0);  // 5 * 0.1 / 0.5
  EXPECT_EQ(rows[0].method, RowMethod::kExact);
  EXPECT_FALSE(rows[1].barrier);
  EXPECT_EQ(rows[1].method, RowMethod::kExact);

  rows = AssignTreatments(info, PenalizedInteriorPoint());
  EXPECT_EQ(rows[0].method, RowMethod::kAugmentedLagrangian);
  EXPECT_TRUE(rows[0].barrier);
  EXPECT_EQ(rows[1].method, RowMethod::kAugmentedLagrangian);

  rows = AssignTreatments(info, presets::FilterSqp());
  EXPECT_EQ(rows[0].method, RowMethod::kPenalized);
  EXPECT_EQ(rows[1].method, RowMethod::kExact);

  rows = AssignTreatments(info, presets::ProximalAl());
  EXPECT_EQ(rows[0].method, RowMethod::kAugmentedLagrangian);
  EXPECT_DOUBLE_EQ(rows[0].multiplier_limit, 1.0);
}

}  // namespace
}  // namespace talweg
