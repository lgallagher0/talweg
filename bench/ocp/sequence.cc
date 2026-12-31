#include "bench/ocp/sequence.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace bench {

std::string Option(const SolverArgs& args, const std::string& name,
                   const std::string& otherwise) {
  for (const auto& [key, value] : args.options) {
    if (key == name) return value;
  }
  return otherwise;
}

bool IsSequenceOption(const std::string& name) {
  return name == "first" || name == "count" || name == "warm" ||
         name == "shift" || name == "perturb" || name == "perturb_size" ||
         name == "one_iteration";
}

bool IsSequence(const SolverArgs& args) {
  constexpr std::string_view kTightening = "_relaxed";
  const std::string& name = args.problem;
  const bool tightening =
      name.size() > kTightening.size() &&
      name.substr(name.size() - kTightening.size()) == kTightening;
  return (name.rfind("mpc_", 0) == 0 || tightening) &&
         name.find('@') == std::string::npos;
}

void PerturbFlat(const SolverArgs& args, FlatOcp* problem) {
  const int seed = std::atoi(Option(args, "perturb", "0").c_str());
  if (seed == 0) return;
  const double size = std::atof(Option(args, "perturb_size", "1e-10").c_str());
  std::mt19937 random(seed);
  std::vector<double> start = problem->x_start();
  const int fixed = problem->ocp().stage(0).num_states;
  for (int i = 0; i < static_cast<int>(start.size()); ++i) {
    const double unit = 2.0 * random() / 4294967295.0 - 1.0;
    if (i < fixed && problem->x_lower()[i] == problem->x_upper()[i]) continue;
    start[i] += size * (1.0 + std::abs(start[i])) * unit;
  }
  problem->set_x_start(std::move(start));
}

std::vector<std::shared_ptr<const CompiledOcp>> LoadSequence(
    const SolverArgs& args) {
  const int first = std::atoi(Option(args, "first", "0").c_str());
  const int count = std::atoi(Option(args, "count", "1000000").c_str());
  std::vector<std::shared_ptr<const CompiledOcp>> members;
  for (int i = first; i - first < count; ++i) {
    try {
      members.push_back(
          CompiledOcp::LoadById(args.problem + "@" + std::to_string(i)));
    } catch (const std::runtime_error&) {
      if (members.empty()) throw;
      break;  // That was the last one.
    }
  }
  return members;
}

SolutionFile ShiftFlat(const FlatOcp& from, const FlatOcp& to,
                       const SolutionFile& solution) {
  SolutionFile out;
  out.x = to.x_start();
  out.z.assign(to.num_variables(), 0.0);
  out.lambda.assign(to.num_constraints(), 0.0);
  const auto copy = [](const std::vector<double>& source, int begin, int size,
                       std::vector<double>* target, int at, int target_size) {
    if (size != target_size) return;
    std::copy_n(source.begin() + begin, size, target->begin() + at);
  };
  const int last = from.ocp().horizon();
  for (int k = 0; k <= last; ++k) {
    const int state = std::min(k + 1, last);
    const int source = k == last ? last : std::min(k + 1, last - 1);
    const StageFunctions &f = from.ocp().stage(source), &g = to.ocp().stage(k);
    copy(solution.x, from.state_offset(state), f.num_states, &out.x,
         to.state_offset(k), g.num_states);
    copy(solution.z, from.state_offset(source), f.num_states, &out.z,
         to.state_offset(k), g.num_states);
    copy(solution.x, from.control_offset(source), f.num_controls, &out.x,
         to.control_offset(k), g.num_controls);
    copy(solution.z, from.control_offset(source), f.num_controls, &out.z,
         to.control_offset(k), g.num_controls);
    if (k < last) {
      copy(solution.lambda, from.gap_offset(source), f.num_states, &out.lambda,
           to.gap_offset(k), g.num_states);
    }
    copy(solution.lambda, from.constraint_offset(source), f.num_constraints,
         &out.lambda, to.constraint_offset(k), g.num_constraints);
  }
  const int parameters = from.ocp().num_parameters();
  copy(solution.x, from.parameter_offset(), parameters, &out.x,
       to.parameter_offset(), parameters);
  // The initial state is known.
  for (int i = 0; i < to.ocp().stage(0).num_states; ++i) {
    if (to.x_lower()[i] == to.x_upper()[i]) out.x[i] = to.x_lower()[i];
  }
  for (std::vector<double>* v : {&out.x, &out.z, &out.lambda}) {
    for (double& value : *v) {
      if (!std::isfinite(value)) value = 0.0;
    }
  }
  return out;
}

int RunSequence(
    const SolverArgs& args,
    const std::function<SolutionFile(FlatOcp&, const SolutionFile*)>& solve) {
  const bool warm = Option(args, "warm", "1") == "1";
  const bool shift = Option(args, "shift", "1") == "1";
  const bool one_iteration = Option(args, "one_iteration", "0") == "1";
  std::vector<std::unique_ptr<FlatOcp>> members;
  for (auto& ocp : LoadSequence(args)) {
    members.push_back(std::make_unique<FlatOcp>(std::move(ocp)));
    PerturbFlat(args, members.back().get());
  }
  SolutionFile start;
  bool has_start = false;
  for (size_t i = 0; i < members.size(); ++i) {
    const SolutionFile solution =
        solve(*members[i], has_start ? &start : nullptr);
    if (!WriteSolutionFile(args.solution_path + "." + std::to_string(i),
                           solution)) {
      return 2;
    }
    has_start = warm && i + 1 < members.size() &&
                (one_iteration || solution.claimed_status == "converged" ||
                 solution.claimed_status == "acceptable");
    if (has_start) {
      start =
          shift ? ShiftFlat(*members[i], *members[i + 1], solution) : solution;
    }
  }
  return 0;
}

}  // namespace bench
