// An observer of your own: collects the objective and the distance to the
// solution at every iteration, for a plot.

#include <cstdio>
#include <memory>
#include <vector>

#include "talweg/talweg.h"

class History final : public talweg::Observer {
 public:
  // Called when a solve starts, so that a second one starts over.
  void OnStart(const talweg::StartView& /*view*/) override {
    objective.clear();
    distance.clear();
  }

  // Called for the guess and after every iteration. The view is valid only
  // here, so copy what you want to keep. kStop would end the solve.
  talweg::Action OnIteration(const talweg::IterationView& view) override {
    objective.push_back(view.objective);
    distance.push_back((*view.x - Eigen::Vector2d(1.0, 1.0)).norm());
    return talweg::Action::kContinue;
  }

  std::vector<double> objective;
  std::vector<double> distance;
};

int main() {
  // Rosenbrock's function, as a sum of squares.
  auto valley = [](auto&& x, auto&& out) {
    out[0] = 10.0 * (x[1] - x[0] * x[0]);
    out[1] = 1.0 - x[0];
  };
  talweg::NlpBuilder builder;
  const talweg::BlockId x = builder.AddVariables(2);
  builder.AddResidual("valley", talweg::Autodiff(2, valley),
                      talweg::LeastSquares{}, {x});

  auto solver = talweg::Solver::Create(builder.Build(),
                                       talweg::presets::LevenbergMarquardt());
  if (!solver.ok()) {
    std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
    return 1;
  }
  // A solver can have several observers.
  auto history = std::make_shared<History>();
  solver->AddObserver(history);
  solver->AddObserver(std::make_shared<talweg::ProgressPrinter>());
  const talweg::SolveResult result = solver->Solve(Eigen::Vector2d(-1.2, 1.0));

  // Columns for gnuplot, a spreadsheet or matplotlib.
  std::printf("\n# iteration objective distance\n");
  for (size_t k = 0; k < history->objective.size(); ++k) {
    std::printf("%zu %.6e %.6e\n", k, history->objective[k],
                history->distance[k]);
  }
  return result.status == talweg::SolveStatus::kConverged ? 0 : 1;
}
