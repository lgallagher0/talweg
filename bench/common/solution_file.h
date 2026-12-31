#pragma once

#include <string>
#include <utility>
#include <vector>

namespace bench {

// What a solver process hands to the harness: its claim, and the point and
// multipliers the claim is about. The checker trusts only x, lambda and z, and
// those only as candidates.
struct SolutionFile {
  // One of: converged, acceptable, infeasible, unbounded, max_iterations,
  // time_limit, failed.
  std::string claimed_status = "failed";
  std::string message;  // The solver's own words. One line.
  int iterations = 0;
  int objective_evaluations = 0;
  int gradient_evaluations = 0;
  int constraint_evaluations = 0;
  int jacobian_evaluations = 0;
  int hessian_evaluations = 0;
  double solve_seconds = 0.0;  // Excludes opening the problem.
  // Part of it spent in the problem's functions, if measured.
  double evaluation_seconds = 0.0;
  // Anything else worth recording, such as seconds spent in linear algebra.
  // Written only, for the harness.
  std::vector<std::pair<std::string, double>> details;
  // In the original variables. Signs follow L = f + lambda' c + z' x.
  std::vector<double> x, lambda, z;
};

// Text format: one "key value..." line per field, vectors with their length
// first. Both return false on failure.
bool WriteSolutionFile(const std::string& path, const SolutionFile& solution);
bool ReadSolutionFile(const std::string& path, SolutionFile* solution);

}  // namespace bench
