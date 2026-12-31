#pragma once

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace bench {

// Every solver program is called as
//
//   <program> <problem> <solution file> <time limit in seconds> [name=value...]
//
// and as `<program> --version` to print the solver's version.
struct SolverArgs {
  std::string problem;
  std::string solution_path;
  double time_limit = 0.0;
  std::vector<std::pair<std::string, std::string>> options;
};

inline bool ParseSolverArgs(int argc, char** argv, SolverArgs* args) {
  if (argc < 4) return false;
  args->problem = argv[1];
  args->solution_path = argv[2];
  args->time_limit = std::strtod(argv[3], nullptr);
  for (int i = 4; i < argc; ++i) {
    const std::string option = argv[i];
    const size_t equals = option.find('=');
    if (equals == std::string::npos) return false;
    args->options.emplace_back(option.substr(0, equals),
                               option.substr(equals + 1));
  }
  return true;
}

}  // namespace bench
