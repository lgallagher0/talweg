// Judges a solution file against its problem and prints one JSON object.
//
//   check_solution <problem> <solution file>
//   check_solution <problem> --describe
//
// The second form prints sizes, and whether the functions are defined at the
// start. `densest` is the most nonzeros in a column of the KKT matrix.
//
// Opens the problem afresh and evaluates everything itself. From the solver it
// takes only x, lambda and z.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "bench/common/kkt_checker.h"
#include "bench/common/solution_file.h"
#include "bench/nlp/nlp_problem.h"

namespace {

void PrintNumber(const char* key, double value, const char* end = ", ") {
  if (std::isfinite(value)) {
    std::printf("\"%s\": %.17g%s", key, value, end);
  } else {
    std::printf("\"%s\": null%s", key, end);  // JSON has no NaN or infinity.
  }
}

int Describe(bench::NlpProblem& p) {
  const size_t n = p.num_variables();
  std::vector<double> gradient(n), c(p.num_constraints());
  std::vector<double> jacobian(p.jacobian_rows().size());
  std::vector<double> hessian(p.hessian_rows().size());
  const std::vector<double> lambda(c.size(), 1.0);
  const double* x = p.x_start().data();
  bool finite = std::isfinite(p.Objective(x));
  p.Gradient(x, gradient.data());
  p.Constraints(x, c.data());
  p.Jacobian(x, jacobian.data());
  p.LagrangianHessian(x, 1.0, lambda.data(), hessian.data());
  for (const auto* values : {&gradient, &c, &jacobian, &hessian}) {
    for (double v : *values) finite = finite && std::isfinite(v);
  }
  std::vector<int> count(n + c.size(), 0);
  for (size_t k = 0; k < jacobian.size(); ++k) {
    ++count[p.jacobian_cols()[k]];
    ++count[n + p.jacobian_rows()[k]];
  }
  for (size_t k = 0; k < hessian.size(); ++k) {
    const int i = p.hessian_rows()[k], j = p.hessian_cols()[k];
    ++count[i];
    if (i != j) ++count[j];
  }
  int densest = 0;
  for (int v : count) densest = std::max(densest, v);
  std::printf(
      "{\"n\": %zu, \"m\": %zu, \"jacobian\": %zu, \"hessian\": %zu, "
      "\"densest\": %d, \"finite_start\": %s, \"seconds\": %.3g}\n",
      n, c.size(), jacobian.size(), hessian.size(), densest,
      finite ? "true" : "false", p.seconds());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: check_solution <problem> <solution file>\n");
    return 2;
  }
  std::string error;
  auto problem = bench::OpenProblem(argv[1], &error);
  if (problem == nullptr) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 2;
  }
  if (std::string(argv[2]) == "--describe") return Describe(*problem);
  bench::SolutionFile solution;
  if (!bench::ReadSolutionFile(argv[2], &solution)) {
    std::fprintf(stderr, "cannot read %s\n", argv[2]);
    return 2;
  }
  const size_t n = problem->num_variables();
  const size_t m = problem->num_constraints();
  if (solution.x.size() != n || solution.lambda.size() != m ||
      solution.z.size() != n) {
    std::fprintf(stderr, "%s: solution has the wrong sizes\n", argv[1]);
    return 2;
  }

  bench::KktPoint point;
  point.x = solution.x;
  point.lambda = solution.lambda;
  point.z = solution.z;
  point.x_lower = problem->x_lower();
  point.x_upper = problem->x_upper();
  point.c_lower = problem->c_lower();
  point.c_upper = problem->c_upper();
  point.objective = problem->Objective(point.x.data());
  point.gradient.resize(n);
  problem->Gradient(point.x.data(), point.gradient.data());
  point.c.resize(m);
  problem->Constraints(point.x.data(), point.c.data());
  point.jacobian_rows = problem->jacobian_rows();
  point.jacobian_cols = problem->jacobian_cols();
  point.jacobian_values.resize(point.jacobian_rows.size());
  problem->Jacobian(point.x.data(), point.jacobian_values.data());

  const bench::KktResiduals residuals = bench::ComputeKktResiduals(point);
  std::printf("{");
  PrintNumber("objective", point.objective);
  PrintNumber("violation", residuals.violation);
  PrintNumber("stationarity", residuals.stationarity);
  PrintNumber("complementarity", residuals.complementarity);
  PrintNumber("multiplier_scale", residuals.scale);
  PrintNumber("infeasibility_stationarity",
              bench::InfeasibilityStationarity(point, 1e-6));
  std::printf("\"kkt_1e-6\": %s, \"kkt_1e-8\": %s}\n",
              bench::IsKktPoint(residuals, 1e-6) ? "true" : "false",
              bench::IsKktPoint(residuals, 1e-8) ? "true" : "false");
  return 0;
}
