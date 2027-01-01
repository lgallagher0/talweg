// One test case per general rule: a config that breaks it and nothing else, so
// each case expects exactly one issue.

#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "slop/solver/check_config.h"
#include "slop/solver/presets.h"

namespace slop {
namespace {

using ::testing::HasSubstr;

ProblemTraits Unconstrained() {
  ProblemTraits traits;
  traits.num_steps = 3;
  return traits;
}

ProblemTraits Constrained() {
  ProblemTraits traits = Unconstrained();
  traits.has_constraints = traits.has_equalities = traits.has_inequalities =
      true;
  traits.groups = {"speed"};
  return traits;
}

ProblemTraits Ocp() {
  ProblemTraits traits = Unconstrained();
  traits.layout = OcpLayout{.stages = {{1, 1}, {1, 0}}};
  traits.is_ocp_problem = true;
  return traits;
}

struct Case {
  std::string name;
  ProblemTraits problem;
  SolverConfig base;
  std::function<void(SolverConfig&)> change;
  std::string field;
  std::string message;
  IssueKind kind = IssueKind::kInvalid;
};

ProblemTraits With(ProblemTraits traits,
                   const std::function<void(ProblemTraits&)>& change) {
  change(traits);
  return traits;
}

std::vector<Case> Cases() {
  using C = SolverConfig;
  using T = ProblemTraits;
  constexpr IssueKind kNo = IssueKind::kNotSupported;
  const C newton = presets::Newton();
  const C ip = presets::InteriorPoint();
  const C sqp = presets::FilterSqp();
  const C ddp = presets::Ddp();
  const C lm = presets::LevenbergMarquardt();
  const T layout_only = With(Ocp(), [](T& t) { t.is_ocp_problem = false; });
  return {
      // Invalid.
      {"RolloutWithoutOcpProblem", layout_only, ddp, [](C&) {}, "step",
       "OcpProblem"},
      {"RolloutWithoutRiccati", Ocp(), ddp, [](C& c) { c.subproblem = Ldl{}; },
       "step", "Riccati"},
      {"RiccatiWithoutOcpLayout", Unconstrained(), newton,
       [](C& c) { c.subproblem = Riccati{}; }, "subproblem", "OCP layout"},
      {"ExactInequalitiesWithoutQp", Constrained(), newton, [](C&) {},
       "inequalities", "QP or LP"},
      {"BarrierOnEqualities", Constrained(), ip,
       [](C& c) { c.equalities = Barrier{}; }, "equalities", "no interior"},
      {"BarrierOnDynamics", Ocp(), ip, [](C& c) { c.dynamics = Barrier{}; },
       "dynamics", "no interior"},
      {"CholeskyWithExactEqualities", Constrained(), ip,
       [](C& c) { c.subproblem = Cholesky{}; }, "subproblem",
       "Exact equalities"},
      {"CholeskyWithDynamics", Ocp(), newton,
       [](C& c) { c.subproblem = Cholesky{}; }, "subproblem", "dynamics"},
      {"SchurWithOcpLayout", Ocp(), newton,
       [](C& c) { c.subproblem = Cholesky{CholeskyBackend::kSchur}; },
       "subproblem", "sparse layout"},
      {"LpWithoutTrustRegion", Constrained(), presets::Slp(),
       [](C& c) { c.mechanism = LineSearch{}; }, "mechanism", "TrustRegion"},
      {"LpWithCurvature", Constrained(), presets::Slp(),
       [](C& c) { c.curvature = GaussNewton{}; }, "curvature", "ZeroCurvature"},
      {"FilterWithoutRelaxation", Constrained(), ip,
       [](C& c) { c.relaxation = NoRelaxation{}; }, "relaxation",
       "Restoration or Elastic"},
      {"RestorationWithPenalizedInequalities", Constrained(), ip,
       [](C& c) {
         c.acceptance = MeritFunction{};
         c.inequalities = AugmentedLagrangian{};
       },
       "relaxation", "penalized inequalities", kNo},
      {"RestorationWithPenalizedBounds",
       With(Ocp(), [](T& t) { t.fixes_later_states = true; }), ddp,
       [](C& c) { c.relaxation = Restoration{}; }, "relaxation",
       "penalized inequalities or bounds", kNo},
      {"NoHessian",
       With(Unconstrained(), [](T& t) { t.missing_objective_hessian = 0; }),
       newton, [](C&) {}, "curvature", "second derivatives"},
      {"NoDynamicsHessian",
       With(Ocp(), [](T& t) { t.missing_dynamics_hessian = 3; }), newton,
       [](C&) {}, "curvature",
       "ExactHessian.dynamics is on, but stage 3 does not supply it"},
      {"NoConstraintHessian",
       With(Constrained(), [](T& t) { t.missing_constraint_hessian = 0; }), ip,
       [](C&) {}, "curvature", "ExactHessian.constraints is on"},

      // Not supported.
      {"RolloutWithPenalizedDynamics", Ocp(), ddp,
       [](C& c) { c.dynamics = AugmentedLagrangian{}; }, "dynamics", "Exact",
       kNo},
      {"RolloutWithFilter", Ocp(), ddp,
       [](C& c) {
         c.acceptance = Filter{};
         c.relaxation = Restoration{};
       },
       "acceptance", "MeritFunction", kNo},
      {"ElasticWithoutQp", Constrained(), ip,
       [](C& c) { c.relaxation = Elastic{}; }, "relaxation", "QP or LP", kNo},
      {"TrustRegionWithoutQp", Constrained(), ip,
       [](C& c) { c.mechanism = TrustRegion{}; }, "mechanism", "QP or LP", kNo},
      {"QpWithBarrier", Constrained(), sqp,
       [](C& c) { c.inequalities = Barrier{}; }, "inequalities", "Exact", kNo},
      {"ZeroCurvatureWithoutTrustRegion", Unconstrained(), newton,
       [](C& c) { c.curvature = ZeroCurvature{}; }, "mechanism", "TrustRegion"},
      {"LBfgsWithQpOnStages", Ocp(), sqp,
       [](C& c) {
         c.curvature = LBfgs{};
         c.subproblem = QpSolver{.backend = QpBackendType::kInterior};
       },
       "curvature", "QuasiNewton", kNo},
      {"LBfgsWithLargeSparseQp",
       With(Unconstrained(),
            [](T& t) {
              t.layout = SparseLayout{};
              t.num_steps = 101;
            }),
       sqp, [](C& c) { c.curvature = LBfgs{}; }, "curvature", "InteriorPoint",
       kNo},
      {"LmWithQp", Unconstrained(), lm,
       [](C& c) {
         c.subproblem = QpSolver{};
         c.inequalities = Exact{};
       },
       "subproblem", "QP or LP", kNo},
      {"FilterWithPenalizedEqualities", Constrained(), ip,
       [](C& c) { c.equalities = AugmentedLagrangian{}; }, "equalities",
       "penalty methods", kNo},
      {"FilterWithPenalizedDynamics", Ocp(), ip,
       [](C& c) { c.dynamics = AugmentedLagrangian{}; }, "dynamics",
       "penalty methods", kNo},
      {"FilterWithPenalizedInequalities", Constrained(), ip,
       [](C& c) { c.inequalities = AugmentedLagrangian{}; }, "inequalities",
       "penalty methods", kNo},

      // Values.
      {"Tolerance", Unconstrained(), newton,
       [](C& c) { c.tolerances.dual = std::nan(""); }, "tolerances",
       "positive"},
      {"AcceptableFactor", Unconstrained(), newton,
       [](C& c) { c.tolerances.acceptable_factor = 0.5; }, "tolerances",
       "acceptable_factor"},
      {"MaxIterations", Unconstrained(), newton,
       [](C& c) { c.max_iterations = -1; }, "max_iterations", "negative"},
      {"MaxSeconds", Unconstrained(), newton,
       [](C& c) { c.max_seconds = -1.0; }, "max_seconds", "negative"},
      {"Threads", Unconstrained(), newton, [](C& c) { c.threads = 0; },
       "threads", "at least 1"},
      {"LineSearchShrink", Unconstrained(), newton,
       [](C& c) { c.mechanism = LineSearch{.shrink = 1.0}; }, "mechanism",
       "shrink"},
      {"Armijo", Unconstrained(), newton,
       [](C& c) { c.acceptance = MeritFunction{.armijo = 0.5}; }, "acceptance",
       "armijo"},
      {"MeritCap", Unconstrained(), newton,
       [](C& c) { c.acceptance = MeritFunction{.max_infeasibility = 0.5}; },
       "acceptance", "max_infeasibility"},
      {"ShiftRange", Unconstrained(), newton,
       [](C& c) { c.convexification = Shift{.initial = 0.0}; },
       "convexification", "initial"},
      {"ShiftGrowth", Unconstrained(), newton,
       [](C& c) { c.convexification = Shift{.growth = 1.0}; },
       "convexification", "growth"},
      {"TrustRegionShrink", Unconstrained(), sqp,
       [](C& c) { c.mechanism = TrustRegion{.shrink = 1.0}; }, "mechanism",
       "shrink"},
      {"TrustRegionShrinkIsNan", Unconstrained(), sqp,
       [](C& c) { c.mechanism = TrustRegion{.shrink = std::nan("")}; },
       "mechanism", "shrink"},
      {"TrustRegionGrow", Unconstrained(), sqp,
       [](C& c) { c.mechanism = TrustRegion{.grow = 0.5}; }, "mechanism",
       "grow"},
      {"TrustRegionInitial", Unconstrained(), sqp,
       [](C& c) { c.mechanism = TrustRegion{.initial_radius = 0.0}; },
       "mechanism", "initial_radius"},
      {"TrustRegionMax", Unconstrained(), sqp,
       [](C& c) { c.mechanism = TrustRegion{.max_radius = 0.0}; }, "mechanism",
       "max_radius"},
      {"TrustRegionInfinite", Unconstrained(), presets::Slp(),
       [](C& c) {
         c.mechanism =
             TrustRegion{.initial_radius = kInfinity, .max_radius = kInfinity};
       },
       "mechanism", "both finite"},
      {"FilterMargin", Constrained(), ip,
       [](C& c) { c.acceptance = Filter{.infeasibility_margin = 1.0}; },
       "acceptance", "infeasibility_margin"},
      {"FilterObjectiveMargin", Constrained(), ip,
       [](C& c) { c.acceptance = Filter{.objective_margin = -1.0}; },
       "acceptance", "objective_margin"},
      {"FilterArmijo", Constrained(), ip,
       [](C& c) { c.acceptance = Filter{.armijo = 1.0}; }, "acceptance",
       "armijo"},
      {"FilterCap", Constrained(), ip,
       [](C& c) { c.acceptance = Filter{.max_infeasibility = 0.0}; },
       "acceptance", "max_infeasibility"},
      {"FunnelShrink", Constrained(), ip,
       [](C& c) { c.acceptance = Funnel{.shrink = -1.0}; }, "acceptance",
       "shrink"},
      {"FunnelMargin", Constrained(), ip,
       [](C& c) { c.acceptance = Funnel{.margin = 1.0}; }, "acceptance",
       "margin"},
      {"FunnelArmijo", Constrained(), ip,
       [](C& c) { c.acceptance = Funnel{.armijo = 1.0}; }, "acceptance",
       "armijo"},
      {"RestorationProximity", Constrained(), ip,
       [](C& c) { c.relaxation = Restoration{.proximity = std::nan("")}; },
       "relaxation", "proximity"},
      {"RestorationReduction", Constrained(), ip,
       [](C& c) { c.relaxation = Restoration{.required_reduction = 0.0}; },
       "relaxation", "required_reduction"},
      {"ElasticWeight", Constrained(), sqp,
       [](C& c) { c.relaxation = Elastic{.initial_weight = 0.0}; },
       "relaxation", "initial_weight"},
      {"BarrierMu", Constrained(), ip,
       [](C& c) { c.inequalities = Barrier{.mu0 = 0.0}; }, "inequalities",
       "mu0"},
      {"BarrierDecrease", Constrained(), ip,
       [](C& c) { c.inequalities = Barrier{.linear_decrease = 1.0}; },
       "inequalities", "linear_decrease"},
      {"BarrierTolerance", Constrained(), ip,
       [](C& c) { c.inequalities = Barrier{.subproblem_tolerance = 0.0}; },
       "inequalities", "subproblem_tolerance"},
      {"BarrierFraction", Constrained(), ip,
       [](C& c) { c.inequalities = Barrier{.min_fraction_to_boundary = 1.5}; },
       "inequalities", "min_fraction_to_boundary"},
      {"BarrierPush", Constrained(), ip,
       [](C& c) { c.inequalities = Barrier{.bound_push = -1.0}; },
       "inequalities", "bound_push"},
      {"BarrierPushFraction", Constrained(), ip,
       [](C& c) { c.inequalities = Barrier{.bound_fraction = 1.5}; },
       "inequalities", "bound_fraction"},
      {"LBfgsMemory", Unconstrained(), newton,
       [](C& c) { c.curvature = LBfgs{.memory = 0}; }, "curvature", "memory"},
      {"ShiftMin", Unconstrained(), newton,
       [](C& c) { c.convexification = Shift{.min = kInfinity}; },
       "convexification", "min <= max"},
      {"GradientScaling", Unconstrained(), newton,
       [](C& c) { c.scaling = GradientScaling{.max_gradient = 0.0}; },
       "scaling", "max_gradient"},
      {"UserScalingSign", Constrained(), ip,
       [](C& c) { c.scaling = UserScaling{.constraints = {{"speed", 0.0}}}; },
       "scaling", "positive"},
      {"UserScalingUnknownGroup", Constrained(), ip,
       [](C& c) { c.scaling = UserScaling{.constraints = {{"sped", 1.0}}}; },
       "scaling", "no constraint called sped"},
      {"UserScalingSize", Unconstrained(), newton,
       [](C& c) { c.scaling = UserScaling{.variables = {1.0, 2.0}}; },
       "scaling", "2 entries"},
  };
}

std::vector<ConfigIssue> Issues(const ProblemTraits& traits,
                                const SolverConfig& config) {
  std::vector<ConfigIssue> issues;
  const SolverConfig resolved = ResolveAuto(traits, config);
  CheckGeneralRules({traits, resolved, issues});
  CheckSqpRules({traits, resolved, issues});
  return issues;
}

class ConfigRulesTest : public ::testing::TestWithParam<Case> {};

TEST_P(ConfigRulesTest, FindsTheIssueAndNothingElse) {
  const Case& c = GetParam();
  SolverConfig config = c.base;
  c.change(config);
  const std::vector<ConfigIssue> issues = Issues(c.problem, config);
  ASSERT_EQ(issues.size(), 1) << ToStatus(issues);
  EXPECT_EQ(issues[0].field, c.field);
  EXPECT_THAT(issues[0].message, HasSubstr(c.message));
  EXPECT_EQ(issues[0].kind, c.kind);
}

INSTANTIATE_TEST_SUITE_P(Rules, ConfigRulesTest, ::testing::ValuesIn(Cases()),
                         [](const auto& info) { return info.param.name; });

// Rules that cannot be broken alone, because the options they are about need
// something else that has a rule of its own.
TEST(ConfigRulesTest, RulesThatOverlapWithOthers) {
  const auto expect = [](const ProblemTraits& traits,
                         const SolverConfig& config, const char* message) {
    std::string all(ToStatus(Issues(traits, config)).message());
    EXPECT_THAT(all, HasSubstr(message));
  };
  SolverConfig config = presets::Newton();
  config.curvature = LBfgs{};
  expect(Ocp(), config, "mixes stages");
  config.curvature = QuasiNewton{};
  ProblemTraits sparse = Unconstrained();
  sparse.layout = SparseLayout{};
  expect(sparse, config, "dense or OCP layout");
  config = presets::LevenbergMarquardt();
  config.curvature = LBfgs{};
  expect(Unconstrained(), config, "LevenbergMarquardt needs GaussNewton");
  config = presets::Ddp();
  config.mechanism = TrustRegion{};
  expect(Ocp(), config, "NonlinearRollout needs a LineSearch");
}

TEST(ConfigRulesTest, SettingsThatDoNotApplyAreIgnored) {
  // No dynamics here, so their handling does not matter.
  SolverConfig config = presets::InteriorPoint();
  config.dynamics = AugmentedLagrangian{};
  EXPECT_THAT(Issues(Constrained(), config), ::testing::IsEmpty());
  // The Schur complement solver handles exact rows, unlike other Choleskys.
  config = presets::InteriorPoint();
  config.subproblem = Cholesky{CholeskyBackend::kSchur};
  ProblemTraits sparse = Constrained();
  sparse.layout = SparseLayout{};
  EXPECT_THAT(Issues(sparse, config), ::testing::IsEmpty());
  // PIQP alone needs no linear solver, so any number of steps will do.
  config = presets::FilterSqp();
  config.curvature = LBfgs{};
  config.convexification = NoConvexification{};
  config.subproblem =
      QpSolver{.backend = QpBackendType::kPiqp, .equality_step = false};
  ProblemTraits stages = Ocp();
  stages.num_steps = 101;
  EXPECT_THAT(Issues(stages, config), ::testing::IsEmpty());
  config = presets::InteriorPoint();
  // A filter without constraints accepts any descent step in the end.
  config.relaxation = NoRelaxation{};
  EXPECT_THAT(Issues(Unconstrained(), config), ::testing::IsEmpty());
}

}  // namespace
}  // namespace slop
