// Every test system for linear solvers can be saved, read and solved again,
// with exactly the same result.

#include <string>
#include <utility>

#include "gtest/gtest.h"
#include "talweg/linalg/backends.h"
#include "talweg/linalg/kkt_test_util.h"
#include "talweg/solver/observer.h"
#include "talweg/solver/subproblem_io.h"

namespace talweg {
namespace {

TEST(SavedSystemsTest, ReplayExactly) {
  const std::string path = ::testing::TempDir() + "/saved_system.txt";
  int count = 0;
  for (const bool dense : {true, false}) {
    const auto collection = MakeTestCollection(1, dense, /*exact_rows=*/true);
    for (size_t i = 0; i < collection.size(); i += 17) {
      const TestSystem& test = *collection[i];
      SCOPED_TRACE(test.name);
      ASSERT_TRUE(SubproblemView({.kkt = &test.system, .rhs = &test.rhs})
                      .Write(path)
                      .ok());
      const auto saved = ReadSubproblem(path);
      ASSERT_TRUE(saved.ok()) << saved.status();
      const auto solve = [&](const KktSystem& system,
                             const Eigen::VectorXd& rhs) {
        const auto solver = WithLowRank(
            *MakeLdl(dense ? LdlBackend::kDense : LdlBackend::kMumps));
        EXPECT_TRUE(solver->Analyze(system).ok());
        const FactorStatus status = solver->Factor(system).status;
        Eigen::MatrixXd v = Eigen::MatrixXd::Zero(rhs.size(), 1);
        if (status == FactorStatus::kOk) solver->Solve(rhs, v);
        return std::pair(status, v);
      };
      const auto before = solve(test.system, test.rhs);
      const auto after = solve(*(*saved)->kkt, (*saved)->rhs);
      EXPECT_EQ(before.first, after.first);
      EXPECT_EQ(before.second, after.second);
      ++count;
    }
  }
  EXPECT_GT(count, 50);
}

}  // namespace
}  // namespace talweg
