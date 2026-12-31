#include "bench/least_squares/nist.h"

#include "gtest/gtest.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace bench {
namespace {

// The objectives of some of these problems are tiny, so the default tolerances
// on absolute gradients would accept points far from the solution.
slop::SolverConfig Accurate() {
  slop::SolverConfig config = slop::presets::LevenbergMarquardt();
  config.tolerances.dual = 1e-10;
  config.max_iterations = 3000;
  return config;
}

TEST(NistTest, DataMatchCertifiedSums) {
  const auto problems = LoadNistProblems(NIST_DATA);
  EXPECT_EQ(problems.size(), 27u);
  for (const NistProblem& problem : problems) {
    SCOPED_TRACE(problem.name);
    auto solver = slop::Solver::Create(MakeNistNlp(problem), Accurate());
    ASSERT_TRUE(solver.ok());
    const double sum = 2.0 * solver->Solve(problem.certified).objective;
    // Lanczos1 fits its data to roundoff.
    EXPECT_NEAR(sum, problem.certified_sum_of_squares,
                1e-8 * problem.certified_sum_of_squares + 1e-20);
  }
}

TEST(NistTest, ConvergesToCertifiedParametersFromTheSecondStart) {
  for (const NistProblem& problem : LoadNistProblems(NIST_DATA)) {
    SCOPED_TRACE(problem.name);
    auto solver = slop::Solver::Create(MakeNistNlp(problem), Accurate());
    ASSERT_TRUE(solver.ok());
    EXPECT_GE(
        CorrectDigits(problem, solver->Solve(problem.starts[1]).solution.x),
        6.0);
  }
}

}  // namespace
}  // namespace bench
