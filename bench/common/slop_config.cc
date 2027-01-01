#include "bench/common/slop_config.h"

#include <cmath>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>

#include "slop/solver/presets.h"

namespace bench {
namespace {

using slop::SolverConfig;

const std::map<std::string, SolverConfig (*)()>& Presets() {
  static const auto* presets = new std::map<std::string, SolverConfig (*)()>{
      {"Newton", slop::presets::Newton},
      {"InteriorPoint", slop::presets::InteriorPoint},
      {"LevenbergMarquardt", slop::presets::LevenbergMarquardt},
      {"ProximalAl", slop::presets::ProximalAl},
      {"FilterSqp", slop::presets::FilterSqp},
      {"FunnelSqp", slop::presets::FunnelSqp},
      {"Slp", slop::presets::Slp},
      {"Slqp", slop::presets::Slqp},
      {"Ddp", slop::presets::Ddp},
  };
  return *presets;
}

// Options that say how to run. All others are lines of the config.
bool IsConfigLine(const std::string& option) {
  static const auto* others = new std::set<std::string>{
      "count",    "first",         "iterates", "layout",
      "manifold", "one_iteration", "perturb",  "perturb_size",
      "preset",   "shift",         "trace",    "warm"};
  return others->count(option) == 0;
}

// Replaces the line "key: ..." or adds it. A new choice for a field drops the
// settings of the old one.
std::string SetLine(const std::string& text, const std::string& key,
                    const std::string& value) {
  std::istringstream lines(text);
  std::string line, result;
  while (std::getline(lines, line)) {
    if (line.rfind(key + ":", 0) == 0 || line.rfind(key + ".", 0) == 0)
      continue;
    result += line + "\n";
  }
  return result + key + ": " + value + "\n";
}

}  // namespace

absl::StatusOr<SolverConfig> MakeSlopConfig(const SolverArgs& args) {
  std::string preset = "InteriorPoint";
  for (const auto& [name, value] : args.options) {
    if (name == "preset") preset = value;
  }
  const auto found = Presets().find(preset);
  if (found == Presets().end()) {
    return absl::InvalidArgumentError("unknown preset " + preset);
  }
  SolverConfig config = found->second();
  // The harness limits time instead. 3000 is also IPOPT's default.
  config.max_iterations = 3000;
  config.max_seconds = args.time_limit;
  std::string text = ToText(config);
  bool changed = false;
  for (const auto& [name, value] : args.options) {
    if (!IsConfigLine(name)) continue;
    text = SetLine(text, name, value);
    changed = true;
  }
  if (!changed) return config;
  return slop::ConfigFromText(text);
}

void PerturbStart(const SolverArgs& args, Eigen::VectorXd* start) {
  int seed = 0;
  double size = 1e-10;
  for (const auto& [name, value] : args.options) {
    if (name == "perturb") seed = std::stoi(value);
    if (name == "perturb_size") size = std::stod(value);
  }
  if (seed == 0) return;
  // Not std::uniform_real_distribution, which differs between libraries.
  std::mt19937 random(seed);
  for (double& value : *start) {
    const double unit = 2.0 * random() / 4294967295.0 - 1.0;
    value += size * (1.0 + std::abs(value)) * unit;
  }
}

const char* SlopClaim(slop::SolveStatus status) {
  switch (status) {
    case slop::SolveStatus::kConverged:
      return "converged";
    case slop::SolveStatus::kAcceptable:
      return "acceptable";
    case slop::SolveStatus::kLocallyInfeasible:
      return "infeasible";
    case slop::SolveStatus::kUnbounded:
      return "unbounded";
    case slop::SolveStatus::kMaxIterations:
      return "max_iterations";
    case slop::SolveStatus::kTimeLimit:
      return "time_limit";
    case slop::SolveStatus::kStopped:
    case slop::SolveStatus::kNumericalFailure:
      return "failed";
  }
  return "failed";
}

}  // namespace bench
