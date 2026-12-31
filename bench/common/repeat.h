// Lets `tw profile` see enough of a short solve.

#pragma once

#include <chrono>
#include <cstdlib>

namespace bench {

// Whether to do the work once more: true for the first TALWEG_REPEAT_SECONDS
// seconds after the first call, and never without that variable.
inline bool Repeat() {
  using Clock = std::chrono::steady_clock;
  static const char* const seconds = std::getenv("TALWEG_REPEAT_SECONDS");
  static const Clock::time_point start = Clock::now();
  return seconds != nullptr &&
         std::chrono::duration<double>(Clock::now() - start).count() <
             std::atof(seconds);
}

}  // namespace bench
