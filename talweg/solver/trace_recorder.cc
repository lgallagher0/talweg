#include "talweg/solver/trace_recorder.h"

#include <cstdio>
#include <fstream>
#include <string>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"

namespace talweg {
namespace {

// Calls visit(column name, value) for every column, in order.
template <typename F>
void ForEachColumn(const TraceRecorder::Row& row, const F& visit) {
  const IterationView& v = row.view;
  visit("iteration", v.iteration);
  visit("in_restoration", static_cast<int>(v.in_restoration));
  visit("objective", v.objective);
  visit("primal", v.residuals.primal);
  visit("dual", v.residuals.dual);
  visit("complementarity", v.residuals.complementarity);
  visit("step_length", v.step_length);
  visit("step_size", v.step_size);
  visit("mu", v.mu);
  visit("rho", v.rho);
  visit("nu", v.nu);
  visit("radius", v.radius);
  visit("damping", v.damping);
  visit("regularization", v.regularization);
  visit("trials", v.trials);
  visit("rejected_undefined", row.undefined);
  visit("rejected_decrease", row.insufficient_decrease);
  visit("rejected_filter", row.filter);
  visit("corrections", row.corrections);
  visit("objective_evaluations", v.evaluations.objective);
  visit("gradient_evaluations", v.evaluations.gradient);
  visit("residual_evaluations", v.evaluations.residuals);
  visit("residual_jacobian_evaluations", v.evaluations.residual_jacobian);
  visit("constraint_evaluations", v.evaluations.constraints);
  visit("jacobian_evaluations", v.evaluations.jacobian);
  visit("hessian_evaluations", v.evaluations.hessian);
  visit("factorizations", v.factorizations);
  visit("qp_iterations", v.qp_iterations);
  visit("seconds", v.seconds);
}

std::string ToText(int value) { return absl::StrCat(value); }
std::string ToText(double value) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.17g", value);
  return text;
}

}  // namespace

void TraceRecorder::OnStart(const StartView&) {
  rows_.clear();
  pending_ = Row();
}

Action TraceRecorder::OnIteration(const IterationView& view) {
  pending_.view = view;
  pending_.view.x = nullptr;
  pending_.view.nlp = nullptr;
  pending_.view.ocp = nullptr;
  rows_.push_back(pending_);
  pending_ = Row();
  return Action::kContinue;
}

void TraceRecorder::OnTrial(const TrialView& view) {
  if (view.is_correction) ++pending_.corrections;
  if (view.accepted) return;
  switch (view.reason) {
    case RejectReason::kNone:
      break;
    case RejectReason::kUndefined:
      ++pending_.undefined;
      break;
    case RejectReason::kInsufficientDecrease:
      ++pending_.insufficient_decrease;
      break;
    case RejectReason::kFilter:
      ++pending_.filter;
      break;
  }
}

std::string TraceRecorder::ToCsv() const {
  std::string out;
  const char* separator = "";
  ForEachColumn(Row(), [&](const char* name, auto) {
    absl::StrAppend(&out, separator, name);
    separator = ",";
  });
  out += "\n";
  for (const Row& row : rows_) {
    separator = "";
    ForEachColumn(row, [&](const char*, auto value) {
      absl::StrAppend(&out, separator, ToText(value));
      separator = ",";
    });
    out += "\n";
  }
  return out;
}

absl::Status TraceRecorder::Write(const std::string& path) const {
  std::ofstream file(path);
  file << ToCsv();
  file.close();
  if (!file) return absl::UnavailableError(absl::StrCat("Cannot write ", path));
  return absl::OkStatus();
}

}  // namespace talweg
