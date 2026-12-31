// Compares one problem's derivatives with central differences near its start
// and prints the largest relative errors. A check of the problem layer:
// ordering, signs, scaling and the patterns.
//
//   check_derivatives <problem>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "bench/nlp/nlp_problem.h"

namespace {

using Matrix = std::vector<std::vector<double>>;

Matrix Dense(const std::vector<int>& rows, const std::vector<int>& cols,
             const std::vector<double>& values, int num_rows, int num_cols,
             bool symmetric) {
  Matrix dense(num_rows, std::vector<double>(num_cols, 0.0));
  for (size_t k = 0; k < values.size(); ++k) {
    dense[rows[k]][cols[k]] += values[k];
    if (symmetric && rows[k] != cols[k]) dense[cols[k]][rows[k]] += values[k];
  }
  return dense;
}

// Gradient of objective_scale * f + lambda' c.
std::vector<double> LagrangianGradient(bench::NlpProblem& p,
                                       const std::vector<double>& x,
                                       double objective_scale,
                                       const std::vector<double>& lambda) {
  std::vector<double> g(x.size());
  p.Gradient(x.data(), g.data());
  for (double& v : g) v *= objective_scale;
  std::vector<double> jacobian(p.jacobian_rows().size());
  p.Jacobian(x.data(), jacobian.data());
  for (size_t k = 0; k < jacobian.size(); ++k) {
    g[p.jacobian_cols()[k]] += lambda[p.jacobian_rows()[k]] * jacobian[k];
  }
  return g;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::string error;
  auto p = bench::OpenProblem(argv[1], &error);
  if (p == nullptr) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 2;
  }
  const int n = p->num_variables();
  const int m = p->num_constraints();
  std::vector<double> x = p->x_start();
  for (int j = 0; j < n; ++j) {
    // Off the start, which is often special, but inside the bounds.
    const double lower = p->x_lower()[j];
    const double upper = p->x_upper()[j];
    x[j] = std::max(x[j], lower) + 1e-2 * (1 + j % 3);
    if (x[j] >= upper) {
      x[j] = std::isfinite(lower) ? 0.5 * (lower + upper) : upper - 1e-2;
    }
  }
  std::vector<double> lambda(m);
  for (int i = 0; i < m; ++i) lambda[i] = 0.5 + i % 4;

  std::vector<double> gradient(n);
  std::vector<double> jacobian_values(p->jacobian_rows().size());
  p->Gradient(x.data(), gradient.data());
  p->Jacobian(x.data(), jacobian_values.data());
  const Matrix jacobian =
      Dense(p->jacobian_rows(), p->jacobian_cols(), jacobian_values, m, n,
            /*symmetric=*/false);

  double gradient_error = 0.0;
  double jacobian_error = 0.0;
  double hessian_error = 0.0;
  const auto update = [](double exact, double estimate, double noise,
                         double* error) {
    const double e = std::abs(exact - estimate) /
                     std::max({1.0, std::abs(exact), 1e6 * noise});
    if (!(e <= *error)) *error = e;
  };
  for (const double objective_scale : {1.0, 2.5, 0.0}) {
    std::vector<double> hessian_values(p->hessian_rows().size());
    p->LagrangianHessian(x.data(), objective_scale, lambda.data(),
                         hessian_values.data());
    const Matrix hessian =
        Dense(p->hessian_rows(), p->hessian_cols(), hessian_values, n, n,
              /*symmetric=*/true);
    for (int j = 0; j < n; ++j) {
      const double h = 1e-6 * std::max(1e-2, std::abs(x[j]));
      std::vector<double> above = x, below = x;
      above[j] += h;
      below[j] -= h;
      const double width = above[j] - below[j];
      const auto g_above =
          LagrangianGradient(*p, above, objective_scale, lambda);
      const auto g_below =
          LagrangianGradient(*p, below, objective_scale, lambda);
      for (int i = 0; i < n; ++i) {
        update(hessian[i][j], (g_above[i] - g_below[i]) / width,
               1e-16 * std::abs(g_above[i]) / h, &hessian_error);
      }
      if (objective_scale != 1.0) continue;
      const double f_above = p->Objective(above.data());
      const double f_below = p->Objective(below.data());
      update(gradient[j], (f_above - f_below) / width,
             1e-16 * std::abs(f_above) / h, &gradient_error);
      std::vector<double> c_above(m), c_below(m);
      p->Constraints(above.data(), c_above.data());
      p->Constraints(below.data(), c_below.data());
      for (int i = 0; i < m; ++i) {
        update(jacobian[i][j], (c_above[i] - c_below[i]) / width,
               1e-16 * std::abs(c_above[i]) / h, &jacobian_error);
      }
    }
  }
  std::printf("%-20s gradient %.1e  jacobian %.1e  hessian %.1e\n", argv[1],
              gradient_error, jacobian_error, hessian_error);
  return 0;
}
