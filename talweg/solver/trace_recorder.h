#pragma once

#include <string>
#include <vector>

#include "absl/status/status.h"
#include "talweg/solver/observer.h"

namespace talweg {

// Records one row per iteration, for convergence plots and debugging.
//
//   auto trace = std::make_shared<talweg::TraceRecorder>();
//   solver.AddObserver(trace);
//   solver.Solve(guess);
//   trace->Write("trace.csv");
//
// Row k describes the step that led to iterate k; row 0 is the starting point.
// Each solve starts over.
class TraceRecorder final : public Observer {
 public:
  struct Row {
    IterationView view;  // Without its pointers.
    // Trials that were turned down on the way here, by reason.
    int undefined = 0;
    int insufficient_decrease = 0;
    int filter = 0;
    int corrections = 0;  // Second-order corrections tried.
  };

  Interest interest() const override {
    return Interest::kIterations | Interest::kTrials;
  }
  void OnStart(const StartView& view) override;
  Action OnIteration(const IterationView& view) override;
  void OnTrial(const TrialView& view) override;

  const std::vector<Row>& rows() const { return rows_; }

  // With a header line. Numbers read back exactly.
  std::string ToCsv() const;
  absl::Status Write(const std::string& path) const;

 private:
  std::vector<Row> rows_;
  Row pending_;  // Rejections since the last row.
};

}  // namespace talweg
