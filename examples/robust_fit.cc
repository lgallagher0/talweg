// Least squares: fits y = a exp(-b t) + c to measurements, two of which are
// wrong. A robust loss limits their influence. The curve has to start at 1,
// which is a constraint.

#include <cmath>
#include <cstdio>
#include <memory>

#include "talweg/talweg.h"

int main() {
  talweg::NlpBuilder builder;
  const talweg::BlockId curve = builder.AddVariables(3);  // a, b, c

  // Each measurement is a block of residuals with a loss of its own.
  for (int i = 0; i < 20; ++i) {
    const double t = 0.25 * i;
    const double noise = 0.01 * std::sin(37.0 * i);
    const double outlier = i == 5 || i == 12 ? 2.0 : 0.0;
    const double y = 0.8 * std::exp(-1.5 * t) + 0.2 + noise + outlier;
    auto error = [t, y](auto&& p, auto&& out) {
      using std::exp;
      out[0] = p[0] * exp(-p[1] * t) + p[2] - y;
    };
    builder.AddResidual("measurement", talweg::Autodiff(1, error),
                        talweg::Huber{.delta = 0.05}, {curve});
  }
  auto start = [](auto&& p, auto&& out) { out[0] = p[0] + p[2]; };
  builder.AddConstraint("start", talweg::Autodiff(1, start), talweg::Equal(1.0),
                        {curve});

  auto solver = talweg::Solver::Create(builder.Build(),
                                       talweg::presets::LevenbergMarquardt());
  if (!solver.ok()) {
    std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
    return 1;
  }
  solver->AddObserver(std::make_shared<talweg::ProgressPrinter>());
  const talweg::SolveResult result =
      solver->Solve(Eigen::Vector3d(1.0, 1.0, 0.0));

  const auto p = curve.In(result.solution.x);
  std::printf("y = %.3f exp(-%.3f t) + %.3f, without noise 0.8, 1.5, 0.2\n",
              p[0], p[1], p[2]);
  return result.status == talweg::SolveStatus::kConverged ? 0 : 1;
}
