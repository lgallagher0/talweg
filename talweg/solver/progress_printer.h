#pragma once

#include <functional>
#include <string>

#include "talweg/solver/observer.h"

namespace talweg {

struct ProgressOptions {
  // Gets each line, without its end. Standard output if empty.
  std::function<void(const std::string& line)> write;
  int every = 1;        // Print iterations 0, every, 2 * every, ...
  bool trials = false;  // Also a line for each trial point.
};

// Prints a table with one line per iteration, and the result.
//
//   solver.AddObserver(std::make_shared<talweg::ProgressPrinter>());
//
// Line k describes iterate k, and the step that led to it:
//
//   iter        "r" marks iterations of restoration
//   compl       complementarity
//   mu, rho, radius, damping, shift
//               of the barrier, the largest penalty, the trust region,
//               Levenberg-Marquardt and the Hessian. Only what the method uses
//   step        step length. "c" marks a step with a second-order correction
//   tries       trial points
//
// A dash stands for zero, or no step.
class ProgressPrinter final : public Observer {
 public:
  explicit ProgressPrinter(ProgressOptions options = {});

  Interest interest() const override {
    return Interest::kIterations | Interest::kTrials;
  }
  void OnStart(const StartView& view) override;
  Action OnIteration(const IterationView& view) override;
  void OnTrial(const TrialView& view) override;
  void OnFinish(const SolveResult& result) override;

 private:
  void PrintHeader() const;

  ProgressOptions options_;
  bool shows_mu_ = false;
  bool shows_rho_ = false;
  bool shows_radius_ = false;
  bool shows_damping_ = false;
  bool shows_shift_ = false;
  int lines_ = 0;           // Iterations printed.
  bool corrected_ = false;  // The accepted trial was a correction.
};

}  // namespace talweg
