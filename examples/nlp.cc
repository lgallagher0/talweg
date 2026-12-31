// A nonlinear program: problem 71 of Hock and Schittkowski.
//
//   minimize    x0 x3 (x0 + x1 + x2) + x2
//   subject to  x0 x1 x2 x3 >= 25
//               x0^2 + x1^2 + x2^2 + x3^2 = 40
//               1 <= x <= 5

#include <cstdio>
#include <memory>

#include "talweg/talweg.h"

int main() {
  // Functions are templates, so that Autodiff can differentiate them. The last
  // argument is the output.
  auto cost = [](auto&& x, auto&& out) {
    out[0] = x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2];
  };
  auto product = [](auto&& x, auto&& out) {
    out[0] = x[0] * x[1] * x[2] * x[3];
  };
  auto sphere = [](auto&& x, auto&& out) { out[0] = x.squaredNorm(); };

  // Terms name the blocks of variables that they depend on. Here there is one.
  // The first argument of Autodiff is the number of outputs.
  talweg::NlpBuilder builder;
  const talweg::BlockId x =
      builder.AddVariables(4, {.lower = 1.0, .upper = 5.0});
  builder.AddObjective("cost", talweg::Autodiff(1, cost), {x});
  builder.AddConstraint("product", talweg::Autodiff(1, product),
                        {.lower = 25.0}, {x});
  builder.AddConstraint("sphere", talweg::Autodiff(1, sphere),
                        talweg::Equal(40.0), {x});

  // Mistakes in the problem or the config are reported here.
  auto solver =
      talweg::Solver::Create(builder.Build(), talweg::presets::InteriorPoint());
  if (!solver.ok()) {
    std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
    return 1;
  }
  solver->AddObserver(std::make_shared<talweg::ProgressPrinter>());
  const talweg::SolveResult result =
      solver->Solve(Eigen::Vector4d(1.0, 5.0, 5.0, 1.0));

  const Eigen::VectorXd& solution = result.solution.x;
  std::printf("x = (%.4f, %.4f, %.4f, %.4f)\n", solution[0], solution[1],
              solution[2], solution[3]);
  return result.status == talweg::SolveStatus::kConverged ? 0 : 1;
}
