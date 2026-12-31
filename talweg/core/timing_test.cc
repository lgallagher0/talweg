#include "talweg/core/timing.h"

#include <chrono>
#include <thread>

#include "gtest/gtest.h"

namespace talweg {
namespace {

TEST(TimeLedgerTest, InnerScopesPauseOuterOnes) {
  const auto sleep = [] {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  };
  const auto begin = std::chrono::steady_clock::now();
  TimeLedger ledger;
  ledger.Start();
  {
    const TimeLedger::Scope qp(&ledger, TimeCategory::kQp);
    sleep();
    {
      const TimeLedger::Scope evaluation(&ledger, TimeCategory::kEvaluation);
      sleep();
    }
  }
  const Timings timings = ledger.Read();
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
          .count();
  EXPECT_GE(timings.qp, 0.005);
  EXPECT_GE(timings.evaluation, 0.005);
  EXPECT_LT(timings.other, timings.qp);
  EXPECT_LE(timings.total(), elapsed + 1e-9);
  EXPECT_EQ(timings.setup, 0.0);
}

}  // namespace
}  // namespace talweg
