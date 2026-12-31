#include "talweg/solver/progress_printer.h"

#include <cstdio>
#include <string>
#include <utility>
#include <variant>

#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"

namespace talweg {
namespace {

constexpr int kLinesPerHeader = 20;

const char* MethodName(const SolverConfig& config) {
  if (std::holds_alternative<QpSolver>(config.subproblem)) return "SQP";
  if (const auto* lp = std::get_if<LpSolver>(&config.subproblem)) {
    return lp->equality_step ? "SLQP" : "SLP";
  }
  if (std::holds_alternative<NonlinearRollout>(config.step)) return "DDP";
  if (std::holds_alternative<LevenbergMarquardt>(config.mechanism)) {
    return "Levenberg-Marquardt";
  }
  if (std::holds_alternative<Barrier>(config.inequalities)) {
    return "interior point";
  }
  if (std::holds_alternative<AugmentedLagrangian>(config.equalities)) {
    return "augmented Lagrangian";
  }
  return "Newton";
}

const char* ToString(RejectReason reason) {
  switch (reason) {
    case RejectReason::kNone:
      return "rejected";
    case RejectReason::kUndefined:
      return "undefined";
    case RejectReason::kInsufficientDecrease:
      return "too little decrease";
    case RejectReason::kFilter:
      return "rejected by the filter";
  }
  return "";
}

// Nine characters, for any value. With two of them for the method, lines have
// 79, which fits any terminal.
std::string Cell(double value) {
  if (value == 0.0) return absl::StrFormat("%9s", "-");
  return absl::StrFormat("%9.1e", value);
}

}  // namespace

ProgressPrinter::ProgressPrinter(ProgressOptions options)
    : options_(std::move(options)) {
  if (!options_.write) {
    options_.write = [](const std::string& line) { std::puts(line.c_str()); };
  }
  if (options_.every < 1) options_.every = 1;
}

void ProgressPrinter::OnStart(const StartView& view) {
  const SolverConfig& config = *view.config;
  shows_mu_ = std::holds_alternative<Barrier>(config.inequalities);
  shows_rho_ =
      (view.num_equalities > 0 && IsAugmentedLagrangian(config.equalities)) ||
      (view.num_inequalities + view.num_bounds > 0 &&
       IsAugmentedLagrangian(config.inequalities)) ||
      (view.ocp != nullptr && IsAugmentedLagrangian(config.dynamics));
  shows_radius_ = std::holds_alternative<TrustRegion>(config.mechanism);
  shows_damping_ = std::holds_alternative<LevenbergMarquardt>(config.mechanism);
  shows_shift_ = std::holds_alternative<Shift>(config.convexification);
  lines_ = 0;
  corrected_ = false;

  std::string line = absl::StrCat("talweg: ", MethodName(config));
  if (view.ocp != nullptr) {
    absl::StrAppend(&line, ", ", view.ocp->num_stages(), " stages");
  }
  options_.write(line);
  options_.write(absl::StrCat("  ", view.num_variables, " variables (",
                              view.num_bounds, " bounded), ",
                              view.num_equalities, " equalities, ",
                              view.num_inequalities, " inequalities"));
}

void ProgressPrinter::PrintHeader() const {
  std::string line = absl::StrFormat("%5s%14s%9s%9s%9s", "iter ", "objective",
                                     "primal", "dual", "compl");
  if (shows_mu_) absl::StrAppendFormat(&line, "%9s", "mu");
  if (shows_rho_) absl::StrAppendFormat(&line, "%9s", "rho");
  if (shows_radius_) absl::StrAppendFormat(&line, "%9s", "radius");
  if (shows_damping_) absl::StrAppendFormat(&line, "%9s", "damping");
  if (shows_shift_) absl::StrAppendFormat(&line, "%9s", "shift");
  absl::StrAppendFormat(&line, "%9s %5s", "step", "tries");
  options_.write(line);
}

Action ProgressPrinter::OnIteration(const IterationView& view) {
  const bool corrected = std::exchange(corrected_, false);
  if (view.iteration % options_.every != 0) return Action::kContinue;
  if (lines_++ % kLinesPerHeader == 0) PrintHeader();
  std::string line = absl::StrFormat(
      "%4d%c%14.6e%9.1e%9.1e%9.1e", view.iteration,
      view.in_restoration ? 'r' : ' ', view.objective, view.residuals.primal,
      view.residuals.dual, view.residuals.complementarity);
  if (shows_mu_) line += Cell(view.mu);
  if (shows_rho_) line += Cell(view.rho);
  if (shows_radius_) line += Cell(view.radius);
  if (shows_damping_) line += Cell(view.damping);
  if (shows_shift_) line += Cell(view.regularization);
  line += Cell(view.step_length);
  line += corrected ? 'c' : ' ';
  line += view.trials == 0 ? absl::StrFormat("%5s", "-")
                           : absl::StrFormat("%5d", view.trials);
  options_.write(line);
  return Action::kContinue;
}

void ProgressPrinter::OnTrial(const TrialView& view) {
  if (view.accepted) corrected_ = view.is_correction;
  // Trials come before the iteration that they lead to.
  if (!options_.trials || (view.iteration + 1) % options_.every != 0) return;
  options_.write(absl::StrFormat(
      "       %-10s %9.2e: objective %14.7e, infeasibility %9.2e, %s",
      view.is_correction ? "correction" : "trial", view.step_length,
      view.objective, view.infeasibility,
      view.accepted ? "accepted" : ToString(view.reason)));
}

void ProgressPrinter::OnFinish(const SolveResult& result) {
  options_.write(absl::StrFormat(
      "%s after %d iterations in %.3g s", talweg::ToString(result.status),
      result.stats.iterations, result.stats.seconds.total()));
  options_.write(
      absl::StrFormat("  objective %.7e, primal %.2e, dual %.2e, compl %.2e",
                      result.objective, result.residuals.primal,
                      result.residuals.dual, result.residuals.complementarity));
  if (!result.message.empty()) {
    options_.write(absl::StrCat("  ", result.message));
  }
}

}  // namespace talweg
