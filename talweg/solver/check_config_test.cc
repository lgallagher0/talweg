#include "talweg/solver/check_config.h"

#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "talweg/problem/test_problems_test_util.h"
#include "talweg/solver/config_test_util.h"
#include "talweg/solver/presets.h"

namespace talweg {
namespace {

using ::testing::HasSubstr;
using ::testing::IsEmpty;

class PlainStage final : public Stage {
 public:
  explicit PlainStage(bool last) {
    structure_.state = Euclidean(1);
    if (!last) structure_.next_state = Euclidean(1);
    structure_.num_controls = last ? 0 : 1;
  }
  const StageStructure& structure() const override { return structure_; }
  std::unique_ptr<Stage> Clone() const override {
    return std::make_unique<PlainStage>(*this);
  }
  StageStructure structure_;
};

// Two stages with every second derivative, and a final one.
OcpProblem PlainOcp() {
  OcpProblem problem(Eigen::VectorXd::Zero(1));
  for (const bool last : {false, true}) {
    PlainStage stage(last);
    stage.structure_.cost_hessian = DerivativeSource::kAnalytic;
    if (!last) stage.structure_.dynamics_hessian = DerivativeSource::kAnalytic;
    problem.AddStages(stage, last ? 1 : 2);
  }
  return problem;
}

using Preset = SolverConfig (*)();

const std::vector<Preset> kPresets = {
    presets::InteriorPoint, PenalizedInteriorPoint, presets::LevenbergMarquardt,
    presets::ProximalAl,    presets::FilterSqp,     presets::FunnelSqp,
    presets::Slp,           presets::Slqp};
const std::vector<Preset> kUnconstrainedPresets = {presets::Newton};
const std::vector<Preset> kOcpPresets = {presets::Ddp};

// Every preset fits the problems it is meant for.
TEST(CheckConfigTest, PresetsFitTheirProblems) {
  const Hs071 constrained;
  for (const Preset preset : kPresets) {
    EXPECT_THAT(CheckConfig(constrained, preset()), IsEmpty());
  }
  DiskRosenbrock unconstrained;
  unconstrained.mutable_structure().constraints.clear();
  for (const Preset preset : kUnconstrainedPresets) {
    EXPECT_THAT(CheckConfig(unconstrained, preset()), IsEmpty());
  }
  const OcpProblem ocp = PlainOcp();
  for (const Preset preset : kOcpPresets) {
    EXPECT_THAT(CheckConfig(ocp, preset()), IsEmpty());
  }
}

TEST(CheckConfigTest, PresetsAreDistinct) {
  std::vector<Preset> all = kPresets;
  for (const auto& more : {kUnconstrainedPresets, kOcpPresets}) {
    all.insert(all.end(), more.begin(), more.end());
  }
  for (size_t i = 0; i < all.size(); ++i) {
    for (size_t j = 0; j < i; ++j) EXPECT_NE(all[i](), all[j]());
  }
}

TEST(CheckConfigTest, TraitsOfAGeneralNlp) {
  ProblemTraits traits = GetTraits(Hs071());
  EXPECT_TRUE(traits.has_equalities);
  EXPECT_TRUE(traits.has_inequalities);
  EXPECT_FALSE(traits.has_residuals);
  EXPECT_EQ(traits.missing_objective_hessian, -1);
  traits = GetTraits(DiskRosenbrock());
  EXPECT_FALSE(traits.has_equalities);
}

TEST(CheckConfigTest, TraitsOfAnOcpNameTheFirstStageThatLacksAPart) {
  OcpProblem problem(Eigen::VectorXd::Zero(1));
  PlainStage stage(/*last=*/false);
  stage.structure_.cost_hessian = DerivativeSource::kAnalytic;
  stage.structure_.dynamics_hessian = DerivativeSource::kAnalytic;
  problem.AddStages(stage, 2);
  problem.AddStages(PlainStage(/*last=*/true), 1);
  ProblemTraits traits = GetTraits(problem);
  EXPECT_TRUE(traits.is_ocp_problem);
  EXPECT_FALSE(traits.has_constraints);
  EXPECT_EQ(traits.missing_objective_hessian, 2);
  EXPECT_EQ(traits.missing_dynamics_hessian, -1);
  EXPECT_EQ(traits.missing_constraint_hessian, -1);
}

TEST(CheckConfigTest, ResolveAuto) {
  ProblemTraits traits;
  SolverConfig config = ResolveAuto(traits, presets::InteriorPoint());
  EXPECT_EQ(std::get<Ldl>(config.subproblem).backend, LdlBackend::kDense);
  traits.layout = SparseLayout{};
  traits.num_steps = 10;
  config = ResolveAuto(traits, presets::InteriorPoint());
  EXPECT_EQ(std::get<Ldl>(config.subproblem).backend, LdlBackend::kDense);
  traits.num_steps = 1000;
  config = ResolveAuto(traits, presets::InteriorPoint());
  EXPECT_EQ(std::get<Ldl>(config.subproblem).backend, LdlBackend::kMumps);
  traits.layout = OcpLayout{};
  config = ResolveAuto(traits, presets::InteriorPoint());
  EXPECT_TRUE(std::holds_alternative<Riccati>(config.subproblem));
}

TEST(CheckConfigTest, ResolvesTheToleranceOfBarrierProblems) {
  const auto tolerance = [](const ProblemTraits& traits,
                            const SolverConfig& config) {
    return std::get<Barrier>(ResolveAuto(traits, config).inequalities)
        .subproblem_tolerance;
  };
  ProblemTraits traits;
  EXPECT_EQ(tolerance(traits, presets::InteriorPoint()), 10.0);
  traits.layout = OcpLayout{};
  EXPECT_EQ(tolerance(traits, presets::InteriorPoint()), 100.0);
  EXPECT_EQ(tolerance(traits, PenalizedInteriorPoint()), 10.0);
  SolverConfig config = presets::InteriorPoint();
  config.inequalities = Barrier{.subproblem_tolerance = 30.0};
  EXPECT_EQ(tolerance(traits, config), 30.0);
}

TEST(CheckConfigTest, OneStatusListsEveryIssue) {
  EXPECT_TRUE(ToStatus({}).ok());
  const absl::Status status =
      ToStatus({{"step", "first", IssueKind::kInvalid},
                {"curvature", "second", IssueKind::kNotSupported}});
  EXPECT_THAT(status.message(), HasSubstr("step: first\ncurvature: second"));
}

}  // namespace
}  // namespace talweg
