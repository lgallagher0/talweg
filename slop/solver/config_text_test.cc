#include <clocale>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "slop/solver/config.h"
#include "slop/solver/config_test_util.h"
#include "slop/solver/presets.h"

namespace slop {
namespace {

using ::testing::HasSubstr;

void ExpectRoundTrip(const SolverConfig& config) {
  const std::string text = ToText(config);
  const absl::StatusOr<SolverConfig> back = ConfigFromText(text);
  ASSERT_TRUE(back.ok()) << back.status() << "\n" << text;
  EXPECT_EQ(*back, config) << text;
  EXPECT_EQ(ToText(*back), text);
}

TEST(ConfigTextTest, PresetsRoundTrip) {
  for (const auto& preset :
       {presets::Newton, presets::InteriorPoint, PenalizedInteriorPoint,
        presets::LevenbergMarquardt, presets::ProximalAl, presets::FilterSqp,
        presets::FunnelSqp, presets::Slp, presets::Slqp, presets::Ddp}) {
    ExpectRoundTrip(preset());
  }
}

TEST(ConfigTextTest, ValuesThatNoPresetUsesRoundTrip) {
  SolverConfig config;
  config.curvature = LBfgs{.update = SecantUpdate::kSr1, .memory = 9};
  config.acceptance = Funnel{.shrink = 0.1 + 0.2};
  config.relaxation = Elastic{.max_weight = 1.0 / 3.0};
  config.subproblem = Cholesky{CholeskyBackend::kSchur};
  config.equalities = AugmentedLagrangian{.max_penalty = 5e-324};
  config.inequalities = Barrier{.mu0 = std::nextafter(0.1, 1.0)};
  config.convexification = NoConvexification{};
  config.scaling =
      UserScaling{.objective = 1e23,
                  .constraints = {{"a: b.c", 2.0},
                                  {" space ", 3.0},
                                  {"", 4.0},
                                  {"line\nbreak", 1.5}},
                  .variables = {0.1, 1e-7, std::numeric_limits<double>::max()}};
  config.max_seconds = 12.3456789012345678;
  config.threads = 4;
  ExpectRoundTrip(config);
  config.scaling = UserScaling{};
  config.curvature = QuasiNewton{SecantUpdate::kSr1};
  ExpectRoundTrip(config);
}

TEST(ConfigTextTest, LocalesDoNotMatter) {
  SolverConfig config = presets::InteriorPoint();
  config.tolerances.primal = 1.2345678901234567e-300;
  config.tolerances.dual = 1.2345678901234567e200;
  config.tolerances.complementarity = 1.2345678901234567e-20;
  config.max_seconds = 1234567.8901234567;
  const std::string text = ToText(config);
  const std::string before = std::setlocale(LC_NUMERIC, nullptr);
  if (std::setlocale(LC_NUMERIC, "de_DE.UTF-8") == nullptr) {
    GTEST_SKIP() << "needs a locale with decimal commas";
  }
  EXPECT_EQ(ToText(config), text);
  std::setlocale(LC_NUMERIC, before.c_str());
}

TEST(ConfigTextTest, MissingLinesMeanDefaultsAndOrderDoesNotMatter) {
  const auto config = ConfigFromText(
      "inequalities.mu0: 0.5\n\n# A comment.\n  inequalities: Barrier\n");
  ASSERT_TRUE(config.ok()) << config.status();
  SolverConfig expected;
  expected.inequalities = Barrier{.mu0 = 0.5};
  EXPECT_EQ(*config, expected);
}

TEST(ConfigTextTest, MistakesAreExplained) {
  const auto message = [](const std::string& text) {
    return std::string(ConfigFromText(text).status().message());
  };
  EXPECT_THAT(message("acceptance: Fliter"), HasSubstr("MeritFunction or"));
  EXPECT_THAT(message("acceptance.nothing: 1"), HasSubstr("not a setting"));
  EXPECT_THAT(message("max_iterations: 1.5"), HasSubstr("an integer"));
  EXPECT_THAT(message("tolerances.dual: x"), HasSubstr("a number"));
  EXPECT_THAT(message("threads: 1\nthreads: 2"), HasSubstr("twice"));
  EXPECT_THAT(message("threads"), HasSubstr("Expected"));
  EXPECT_THAT(message("subproblem: Ldl\nsubproblem.backend: Best"),
              HasSubstr("Auto or Dense"));
}

}  // namespace
}  // namespace slop
