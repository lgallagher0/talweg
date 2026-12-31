// Judges a solution file against its control problem and prints one JSON
// object, like bench/nlp/check_solution.
//
//   check_ocp_solution <problem> <solution file>
//   check_ocp_solution --derivatives <problem>
//
// The second form compares every derivative with central differences near the
// starting point and prints the largest relative errors.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <random>
#include <string>

#include "bench/common/kkt_checker.h"
#include "bench/common/solution_file.h"
#include "bench/ocp/flat_ocp.h"

namespace {

void PrintNumber(const char* key, double value, const char* end = ", ") {
  if (std::isfinite(value)) {
    std::printf("\"%s\": %.17g%s", key, value, end);
  } else {
    std::printf("\"%s\": null%s", key, end);  // JSON has no NaN or infinity.
  }
}

int Check(const std::string& id, const std::string& path) {
  bench::FlatOcp problem(bench::CompiledOcp::LoadById(id));
  bench::SolutionFile solution;
  if (!bench::ReadSolutionFile(path, &solution)) {
    std::fprintf(stderr, "cannot read %s\n", path.c_str());
    return 2;
  }
  const size_t n = problem.num_variables();
  const size_t m = problem.num_constraints();
  if (solution.x.size() != n || solution.lambda.size() != m ||
      solution.z.size() != n) {
    std::fprintf(stderr, "%s: solution has the wrong sizes\n", id.c_str());
    return 2;
  }
  bench::KktPoint point;
  point.x = solution.x;
  point.lambda = solution.lambda;
  point.z = solution.z;
  point.x_lower = problem.x_lower();
  point.x_upper = problem.x_upper();
  point.c_lower = problem.c_lower();
  point.c_upper = problem.c_upper();
  point.objective = problem.Objective(point.x.data());
  point.gradient.resize(n);
  problem.Gradient(point.x.data(), point.gradient.data());
  point.c.resize(m);
  problem.Constraints(point.x.data(), point.c.data());
  point.jacobian_rows = problem.jacobian_rows();
  point.jacobian_cols = problem.jacobian_cols();
  point.jacobian_values.resize(point.jacobian_rows.size());
  problem.Jacobian(point.x.data(), point.jacobian_values.data());

  const bench::KktResiduals residuals = bench::ComputeKktResiduals(point);
  std::printf("{");
  PrintNumber("objective", point.objective);
  PrintNumber("violation", residuals.violation);
  PrintNumber("stationarity", residuals.stationarity);
  PrintNumber("complementarity", residuals.complementarity);
  PrintNumber("multiplier_scale", residuals.scale);
  // Costly on long horizons, and only used for claims of infeasibility.
  PrintNumber("infeasibility_stationarity",
              solution.claimed_status == "infeasible"
                  ? bench::InfeasibilityStationarity(point, 1e-6)
                  : INFINITY);
  std::printf("\"kkt_1e-6\": %s, \"kkt_1e-8\": %s}\n",
              bench::IsKktPoint(residuals, 1e-6) ? "true" : "false",
              bench::IsKktPoint(residuals, 1e-8) ? "true" : "false");
  return 0;
}

// Compares directional derivatives along random directions.
int CheckDerivatives(const std::string& id) {
  bench::FlatOcp problem(bench::CompiledOcp::LoadById(id));
  const int n = problem.num_variables();
  const int m = problem.num_constraints();
  std::mt19937 random(0);
  std::normal_distribution<double> normal;
  double gradient_error = 0.0, jacobian_error = 0.0, hessian_error = 0.0;
  for (int trial = 0; trial < 3; ++trial) {
    // Stay close to the start, inside the bounds: some models have domains.
    std::vector<double> x = problem.x_start(), d(n), lambda(m);
    for (int i = 0; i < n; ++i) {
      const double size = std::max(1.0, std::abs(x[i]));
      x[i] += 1e-2 * size * std::abs(normal(random));
      x[i] = std::clamp(x[i], problem.x_lower()[i], problem.x_upper()[i]);
      // Fixed variables stay: quadpendulum starts exactly on a kink.
      const bool fixed = problem.x_lower()[i] == problem.x_upper()[i];
      d[i] = fixed ? 0.0 : size * normal(random);
    }
    for (double& value : lambda) value = normal(random);
    const double h = 1e-6;
    std::vector<double> low = x, high = x;
    for (int i = 0; i < n; ++i) low[i] -= h * d[i], high[i] += h * d[i];

    // Gradient of the Lagrangian, from first derivatives.
    std::vector<double> values(problem.jacobian_rows().size());
    const auto lagrangian_gradient = [&](const std::vector<double>& at) {
      std::vector<double> g(n);
      problem.Gradient(at.data(), g.data());
      problem.Jacobian(at.data(), values.data());
      for (size_t e = 0; e < values.size(); ++e) {
        g[problem.jacobian_cols()[e]] +=
            values[e] * lambda[problem.jacobian_rows()[e]];
      }
      return g;
    };
    std::vector<double> gradient(n);
    problem.Gradient(x.data(), gradient.data());
    double slope = 0.0, scale = 1.0;
    for (int i = 0; i < n; ++i) {
      slope += gradient[i] * d[i];
      scale = std::max(scale, std::abs(gradient[i] * d[i]));
    }
    const double difference =
        (problem.Objective(high.data()) - problem.Objective(low.data())) /
        (2 * h);
    gradient_error =
        std::max(gradient_error, std::abs(slope - difference) / scale);

    std::vector<double> product(m, 0.0), size(m, 1.0), c_low(m), c_high(m);
    problem.Jacobian(x.data(), values.data());
    for (size_t e = 0; e < values.size(); ++e) {
      const double term = values[e] * d[problem.jacobian_cols()[e]];
      product[problem.jacobian_rows()[e]] += term;
      double& largest = size[problem.jacobian_rows()[e]];
      largest = std::max(largest, std::abs(term));
    }
    problem.Constraints(low.data(), c_low.data());
    problem.Constraints(high.data(), c_high.data());
    for (int i = 0; i < m; ++i) {
      jacobian_error = std::max(
          jacobian_error,
          std::abs(product[i] - (c_high[i] - c_low[i]) / (2 * h)) / size[i]);
    }

    std::vector<double> curvature(problem.hessian_rows().size());
    problem.LagrangianHessian(x.data(), 1.0, lambda.data(), curvature.data());
    std::vector<double> image(n, 0.0), largest(n, 1.0);
    for (size_t e = 0; e < curvature.size(); ++e) {
      const int i = problem.hessian_rows()[e], j = problem.hessian_cols()[e];
      const auto add = [&](int row, int column) {
        const double term = curvature[e] * d[column];
        image[row] += term;
        largest[row] = std::max(largest[row], std::abs(term));
      };
      add(i, j);
      if (i != j) add(j, i);
    }
    const std::vector<double> g_low = lagrangian_gradient(low);
    const std::vector<double> g_high = lagrangian_gradient(high);
    for (int i = 0; i < n; ++i) {
      const double reference =
          std::max({largest[i], std::abs(g_high[i]) * 1e-3, std::abs(d[i])});
      hessian_error = std::max(
          hessian_error,
          std::abs(image[i] - (g_high[i] - g_low[i]) / (2 * h)) / reference);
    }
  }
  std::printf("{\"problem\": \"%s\", ", id.c_str());
  PrintNumber("gradient_error", gradient_error);
  PrintNumber("jacobian_error", jacobian_error);
  PrintNumber("hessian_error", hessian_error, "}\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr,
                 "usage: check_ocp_solution <problem> <solution file>\n"
                 "       check_ocp_solution --derivatives <problem>\n");
    return 2;
  }
  try {
    if (std::string(argv[1]) == "--derivatives") {
      return CheckDerivatives(argv[2]);
    }
    return Check(argv[1], argv[2]);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 2;
  }
}
