#include "bench/common/talweg_config.h"

#include <cmath>
#include <map>
#include <random>
#include <sstream>
#include <string>

#include "talweg/solver/presets.h"

namespace bench {
namespace {

using talweg::SolverConfig;

const std::map<std::string, SolverConfig (*)()>& Presets() {
  static const auto* presets = new std::map<std::string, SolverConfig (*)()>{
      {"Newton", talweg::presets::Newton},
      {"InteriorPoint", talweg::presets::InteriorPoint},
      {"LevenbergMarquardt", talweg::presets::LevenbergMarquardt},
      {"ProximalAl", talweg::presets::ProximalAl},
      {"FilterSqp", talweg::presets::FilterSqp},
      {"FunnelSqp", talweg::presets::FunnelSqp},
      {"Slp", talweg::presets::Slp},
      {"Slqp", talweg::presets::Slqp},
      {"Ddp", talweg::presets::Ddp},
  };
  return *presets;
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

absl::StatusOr<SolverConfig> MakeTalwegConfig(const SolverArgs& args) {
  std::string preset = "InteriorPoint";
  for (const auto& [name, value] : args.options) {
    if (name == "preset") preset = value;
  }
  const auto found = Presets().find(preset);
  if (found == Presets().end()) {
    return absl::InvalidArgumentError("unknown preset " + preset);
  }
  SolverConfig config = found->second();
  // The harness limits time. IPOPT's own limit is 3000 too.
  config.max_iterations = 3000;
  config.max_seconds = args.time_limit;
  std::string text = ToText(config);
  bool changed = false;
  for (const auto& [name, value] : args.options) {
    if (name == "preset" || name == "layout" || name == "trace" ||
        name == "iterates" || name == "manifold" || name == "perturb" ||
        name == "warm" || name == "first" || name == "count" ||
        name == "shift" || name == "perturb_size" || name == "one_iteration") {
      continue;
    }
    text = SetLine(text, name, value);
    changed = true;
  }
  if (!changed) return config;
  return talweg::ConfigFromText(text);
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

const char* TalwegClaim(talweg::SolveStatus status) {
  switch (status) {
    case talweg::SolveStatus::kConverged:
      return "converged";
    case talweg::SolveStatus::kAcceptable:
      return "acceptable";
    case talweg::SolveStatus::kLocallyInfeasible:
      return "infeasible";
    case talweg::SolveStatus::kUnbounded:
      return "unbounded";
    case talweg::SolveStatus::kMaxIterations:
      return "max_iterations";
    case talweg::SolveStatus::kTimeLimit:
      return "time_limit";
    case talweg::SolveStatus::kStopped:
    case talweg::SolveStatus::kNumericalFailure:
      return "failed";
  }
  return "failed";
}

}  // namespace bench
