// Whether every solver starts where it is told to. FATROP's runner once ignored
// moved starts, and one start was then counted as eight.

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench/ocp/compiled_ocp.h"
#include "gtest/gtest.h"

namespace bench {
namespace {

// The first point of every stage at which a runner evaluates anything, as text.
std::set<std::string> FirstPoints(const std::string& runner,
                                  const std::string& problem,
                                  const std::string& options) {
  const std::string path = testing::TempDir() + "starts_test_points";
  std::filesystem::remove(path);
  const std::string command = "TALWEG_FIRST_POINT='" + path + "' '" + runner +
                              "' " + problem + " '" + testing::TempDir() +
                              "starts_test_solution' 10 " + options +
                              " > /dev/null";
  EXPECT_EQ(std::system(command.c_str()), 0) << command;
  std::ifstream file(path);
  std::set<std::string> points;
  for (std::string line; std::getline(file, line);) points.insert(line);
  return points;
}

TEST(StartsTest, EverySolverStartsFromTheMovedGuess) {
  std::vector<std::string> runners;
  std::istringstream list(RUNNERS);
  for (std::string path; std::getline(list, path, ',');) {
    runners.push_back(path);
  }
  // The second has a parameter.
  for (const std::string problem : {"pendulum", "brachistochrone"}) {
    try {
      CompiledOcp::LoadById(problem);
    } catch (const std::runtime_error&) {
      GTEST_SKIP() << "run bench/ocp/export.py first";
    }
    std::set<std::string> given, moved;
    for (const std::string& runner : runners) {
      SCOPED_TRACE(problem + ", " + runner);
      // It has no free parameters.
      if (problem == "brachistochrone" && runner.ends_with("run_ocp_acados")) {
        continue;
      }
      const auto first = FirstPoints(runner, problem, "");
      const auto second =
          FirstPoints(runner, problem, "perturb=1 perturb_size=0.01");
      ASSERT_FALSE(first.empty());
      EXPECT_NE(first, second);
      if (given.empty()) {
        given = first;
        moved = second;
      }
      EXPECT_EQ(first, given);
      EXPECT_EQ(second, moved);
    }
  }
}

}  // namespace
}  // namespace bench
