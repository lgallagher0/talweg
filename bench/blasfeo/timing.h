#pragma once

#include <algorithm>
#include <chrono>

namespace bench {

// Shortest time of a call in nanoseconds, the least disturbed by other
// processes. Calls are grouped, because the clock ticks only every 42 ns.
template <typename Function>
double ShortestTime(const Function& function) {
  using Clock = std::chrono::steady_clock;
  const auto time = [&](int calls) {
    const auto start = Clock::now();
    for (int i = 0; i < calls; ++i) function();
    return std::chrono::duration<double, std::nano>(Clock::now() - start)
        .count();
  };
  int calls = 1;
  while (time(calls) < 2e4) calls *= 2;
  double best = 1e30;
  double total = 0.0;
  while (total < 5e7) {
    const double sample = time(calls);
    best = std::min(best, sample / calls);
    total += sample;
  }
  return best;
}

}  // namespace bench
