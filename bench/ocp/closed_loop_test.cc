#include "bench/ocp/closed_loop.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "bench/ocp/compiled_ocp.h"
#include "gtest/gtest.h"
#include "talweg/solver/presets.h"

namespace bench {
namespace {

using talweg::SolveStatus;

double TotalCost(const std::vector<LoopSample>& samples) {
  double cost = 0.0;
  for (const LoopSample& s : samples) cost += s.cost;
  return cost;
}

class ClosedLoopTest : public testing::TestWithParam<const char*> {
 protected:
  void SetUp() override {
    try {
      CompiledOcp::LoadById(std::string(GetParam()) + "@0");
    } catch (const std::runtime_error&) {
      GTEST_SKIP() << "run bench/ocp/export.py first";
    }
  }
  std::vector<LoopSample> Run(LoopOptions options) {
    options.sequence = GetParam();
    options.config = talweg::presets::InteriorPoint();
    auto samples = RunClosedLoop(options);
    EXPECT_TRUE(samples.ok()) << samples.status();
    return samples.ok() ? *samples : std::vector<LoopSample>(1);
  }
};

TEST_P(ClosedLoopTest, SolvesEverySampleFromTheLast) {
  for (const int seed : {1, 2, 3}) {
    const std::vector<LoopSample> samples = Run({.seed = seed});
    int iterations = 0;
    for (size_t i = 0; i < samples.size(); ++i) {
      EXPECT_EQ(samples[i].status, SolveStatus::kConverged)
          << "seed " << seed << ", sample " << i;
      if (i > 0) iterations += samples[i].iterations;
    }
    // Cold solves of the recorded members take 20 and 14 on average.
    EXPECT_LT(iterations, 10 * (samples.size() - 1));
  }
}

// Real-time iterations and feedback cost little, although no solve converges.
TEST_P(ClosedLoopTest, ShortcutsAreNearlyAsGood) {
  for (const int seed : {1, 2, 3}) {
    const double best = TotalCost(Run({.seed = seed}));
    for (const bool prepare : {false, true}) {
      const std::vector<LoopSample> samples =
          Run({.seed = seed, .iterations = 3, .prepare = prepare});
      for (size_t i = 1; i < samples.size(); ++i) {
        EXPECT_LE(samples[i].iterations, 3);
        EXPECT_TRUE(std::isfinite(samples[i].cost));
      }
      EXPECT_LT(TotalCost(samples), 1.1 * best)
          << "seed " << seed << ", prepare " << prepare;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Robots, ClosedLoopTest,
                         testing::Values("mpc_arm6", "mpc_quadrotor"));

}  // namespace
}  // namespace bench
