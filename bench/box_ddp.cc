// Paired cold starts, one solver construction per method and case.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../examples/box_problems.h"

namespace {
using Clock = std::chrono::steady_clock;
struct Run {
  slop::Solver solver;
  slop::Trajectory guess;
  slop::SolveResult result;
  std::vector<double> times;
  void Sample(bool record) {
    auto start = Clock::now();
    solver.Solve(guess, &result);
    double us =
        std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    if (record) times.push_back(us);
  }
  void Print(const char* name, const char* method, int budget, double limit) {
    std::sort(times.begin(), times.end());
    const auto& r = result;
    double violation = 0;
    int active = 0;
    for (slop::Index k = 0; k < r.solution.num_stages(); ++k) {
      auto u = r.solution.control(k);
      for (slop::Index i = 0; i < u.size(); ++i) {
        double excess = std::abs(u[i]) - (i == 0 ? limit : 3.);
        if (u.size() == 4) {
          const double caps[] = {1., 2., 0.6, 1.4};
          excess = std::max(-u[i], u[i] - caps[i]);
        }
        violation = std::max(violation, excess);
        active += excess >= -1e-6;
      }
    }
    std::printf(
        "%s,%s,%d,%s,%.2f,%.2f,%d,%d,%d,%d,%d,%.9g,%.3g,%.3g,%.3g,%.3g\n", name,
        method, budget, slop::ToString(r.status), times[times.size() / 2],
        times[times.size() * 95 / 100], r.stats.iterations,
        r.stats.outer_iterations, r.stats.rejected_steps,
        r.stats.factorizations, active, r.objective, violation,
        r.residuals.primal, r.residuals.dual, r.residuals.complementarity);
  }
};
template <class Make>
void Compare(const char* name, Make make, double limit, int budget, int samples,
             bool warm = false) {
  slop::Trajectory prior;
  if (warm) {
    auto reference =
        slop::Solver::Create(make(), slop::presets::InteriorPoint()).value();
    auto plan = reference.Solve(reference.MakeTrajectory());
    if (plan.status != slop::SolveStatus::kConverged) std::abort();
    prior = plan.solution;
    prior.ShiftHorizon();
  }
  auto setup = [&](bool box) {
    auto config = slop::presets::Ddp();
    config.step = slop::NonlinearRollout{.box_controls = box};
    config.max_iterations = budget;
    auto solver = slop::Solver::Create(make(), config).value();
    auto guess = solver.MakeTrajectory();
    if (warm) {
      prior.CopyTo(&guess);
      Eigen::VectorXd state = guess.state(0);
      state[0] += 0.05;
      if (!solver.SetInitialState(state).ok()) std::abort();
    }
    return Run{std::move(solver), std::move(guess), {}, {}};
  };
  Run al = setup(false), box = setup(true);
  for (int i = -4; i < samples; ++i) {
    (i % 2 ? al : box).Sample(i >= 0);
    (i % 2 ? box : al).Sample(i >= 0);
  }
  al.Print(name, "AL", budget, limit);
  box.Print(name, "Box", budget, limit);
}
}  // namespace
int main(int argc, char** argv) {
  int samples = argc > 1 ? std::max(1, std::atoi(argv[1])) : 101;
  std::puts(
      "case,method,budget,status,median_us,p95_us,steps,outer,reject,factors,"
      "active,cost,box_error,primal,dual,complementarity");
  using namespace box_examples;
  for (int budget : {200, 3}) {
    Compare("cart", [] { return Cart(1.); }, 1., budget, samples);
    Compare("lane", [] { return Lane(false); }, 0.3, budget, samples);
    Compare("brakes", Brakes, 1., budget, samples);
    Compare("mixed", [] { return Lane(true); }, 0.3, budget, samples);
    Compare(
        "shifted_lane", [] { return Lane(false); }, 0.3, budget, samples, true);
    Compare("loose", [] { return Cart(20.); }, 20., budget, samples);
  }
}
