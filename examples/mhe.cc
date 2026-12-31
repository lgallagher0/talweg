// Moving horizon estimation of a drifting sensor bias. The state follows
// x[k+1] = x[k] + w[k]. Each reading is x[k] plus measurement noise.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <utility>

#include "slop/slop.h"

constexpr int kIntervals = 4;
constexpr std::array kReadings{1.2, 0.7, 1.3, 1.6, 0.9, 1.8, 2.1, 1.7, 2.4};

int main() {
  // Residuals read these values by reference. Update them between solves.
  std::array<double, kIntervals + 1> window{};
  double prior = 0.0;
  slop::OcpProblem problem(Eigen::VectorXd::Zero(1));
  problem.FreeInitialState();
  for (int k = 0; k <= kIntervals; ++k) {
    slop::StageBuilder stage(slop::Euclidean(1), k < kIntervals ? 1 : 0);
    if (k == 0) {
      auto arrival = [&prior](auto&& x, auto&& /*w*/, auto&& out) {
        out[0] = x[0] - prior;
      };
      stage.AddResidual("arrival", slop::Autodiff(1, arrival));
    }
    auto reading = [&window, k](auto&& x, auto&& /*w*/, auto&& out) {
      out[0] = x[0] - window[k];
    };
    stage.AddResidual("reading", slop::Autodiff(1, reading));
    if (k < kIntervals) {
      // The unknown process disturbance occupies the control slot.
      auto step = [](auto&& x, auto&& w, auto&& next) {
        next[0] = x[0] + w[0];
      };
      auto noise = [](auto&& /*x*/, auto&& w, auto&& out) {
        out[0] = std::sqrt(2.0) * w[0];
      };
      stage.SetDynamics(slop::Autodiff(1, step));
      stage.AddResidual("process", slop::Autodiff(1, noise));
    }
    problem.AddStage(stage.Build());
  }

  auto solver =
      slop::Solver::Create(std::move(problem), slop::presets::InteriorPoint());
  if (!solver.ok()) {
    std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
    return 1;
  }
  slop::Trajectory guess = solver->MakeTrajectory();
  std::printf("sample  reading  smoothed_start  current\n");
  double filtered = prior;
  for (int t = 0; t < static_cast<int>(kReadings.size()); ++t) {
    // Independent check using all readings. With prior and sensor variance
    // 1, the posterior variance is 1/2. Process variance 1/2 restores it to 1.
    filtered = (filtered + kReadings[t]) / 2;
    if (t < kIntervals) continue;
    std::copy_n(kReadings.begin() + t - kIntervals, window.size(),
                window.begin());
    auto result = solver->Solve(guess);
    if (result.status != slop::SolveStatus::kConverged) {
      std::fprintf(stderr, "%s\n", slop::ToString(result.status));
      return 1;
    }
    const double current = result.solution.state(kIntervals)[0];
    std::printf("%6d %8.2f %15.5f %8.5f\n", t, window.back(),
                result.solution.state(0)[0], current);
    if (!(std::abs(current - filtered) < 1e-6)) return 1;

    // Only the departing reading enters the next prior. The smoothed
    // state already includes the other readings, which we will use again.
    prior = (prior + window.front()) / 2;
    guess = std::move(result.solution);
    guess.ShiftHorizon();
  }
}
