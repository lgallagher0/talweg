// Compares ways to run the closed loops, over several series of disturbances.
//
//   bench_closed_loop [number of series]

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

#include "bench/ocp/closed_loop.h"
#include "talweg/solver/presets.h"

namespace {

struct Mode {
  const char* name;
  int iterations;
  bool prepare;
};

int Run(int num_seeds) {
  std::printf("%-15s%-24s%10s%10s%11s%13s%11s%11s\n", "sequence", "mode",
              "cost", "clearance", "converged", "iterations", "delay ms",
              "worst ms");
  for (const char* sequence : {"mpc_arm6", "mpc_quadrotor"}) {
    for (const Mode& mode :
         {Mode{"converge", -1, false}, Mode{"converge, prepared", -1, true},
          Mode{"3 iterations", 3, false},
          Mode{"3 iterations, prepared", 3, true},
          Mode{"1 iteration", 1, false},
          Mode{"1 iteration, prepared", 1, true}}) {
      double cost = 0.0, clearance = 1e300;
      int converged = 0, iterations = 0;
      std::vector<double> delays;
      for (int seed = 1; seed <= num_seeds; ++seed) {
        const auto samples =
            bench::RunClosedLoop({.sequence = sequence,
                                  .config = talweg::presets::InteriorPoint(),
                                  .seed = seed,
                                  .iterations = mode.iterations,
                                  .prepare = mode.prepare});
        if (!samples.ok()) {
          std::fprintf(stderr, "%s\n", samples.status().ToString().c_str());
          return 1;
        }
        for (const bench::LoopSample& s : *samples) {
          cost += s.cost;
          clearance = std::min(clearance, s.clearance);
          converged += s.status == talweg::SolveStatus::kConverged;
          iterations += s.iterations;
          if (&s != &samples->front()) delays.push_back(1e3 * s.delay_seconds);
        }
      }
      std::sort(delays.begin(), delays.end());
      const auto count = static_cast<double>(delays.size() + num_seeds);
      std::printf("%-15s%-24s%10.4f%10.4f%10.0f%%%13.2f%11.3f%11.3f\n",
                  sequence, mode.name, cost / num_seeds, clearance,
                  100.0 * converged / count, iterations / count,
                  delays[delays.size() / 2], delays.back());
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(argc > 1 ? std::max(1, std::atoi(argv[1])) : 5);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
