#pragma once

#include <array>
#include <chrono>

namespace talweg {

enum class TimeCategory { kSetup, kEvaluation, kLinearAlgebra, kQp, kOther };

// Seconds. Every moment belongs to one category, so they add up to the total.
struct Timings {
  double setup = 0.0;
  double evaluation = 0.0;  // User code, and work done around it.
  double linear_algebra = 0.0;
  double qp = 0.0;
  double other = 0.0;

  double total() const {
    return setup + evaluation + linear_algebra + qp + other;
  }
};

// Splits time between categories. Starting an inner scope pauses the outer one.
// Used by the solver's thread only.
class TimeLedger {
 public:
  // Starts from zero, with `category` running.
  void Start(TimeCategory category = TimeCategory::kOther) {
    seconds_ = {};
    current_ = category;
    since_ = Clock::now();
  }

  Timings Read() {
    Switch(current_);
    return {seconds_[0], seconds_[1], seconds_[2], seconds_[3], seconds_[4]};
  }

  class [[nodiscard]] Scope {
   public:
    // `ledger` may be null, and then nothing is recorded.
    Scope(TimeLedger* ledger, TimeCategory category) : ledger_(ledger) {
      if (ledger_ != nullptr) outer_ = ledger_->Switch(category);
    }
    ~Scope() {
      if (ledger_ != nullptr) ledger_->Switch(outer_);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

   private:
    TimeLedger* ledger_;
    TimeCategory outer_ = TimeCategory::kOther;
  };

 private:
  using Clock = std::chrono::steady_clock;

  TimeCategory Switch(TimeCategory next) {
    const Clock::time_point now = Clock::now();
    seconds_[static_cast<int>(current_)] +=
        std::chrono::duration<double>(now - since_).count();
    since_ = now;
    const TimeCategory previous = current_;
    current_ = next;
    return previous;
  }

  std::array<double, 5> seconds_ = {};
  TimeCategory current_ = TimeCategory::kOther;
  Clock::time_point since_ = Clock::now();
};

}  // namespace talweg
