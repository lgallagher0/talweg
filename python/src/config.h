#pragma once

#include <vector>

#include "python/src/common.h"
#include "talweg/solver/config.h"

namespace talweg::python {

// A SolverConfig whose fields are Python objects. So `config.inequalities.mu0 =
// 0.01` changes the config, and an option that somebody still holds stays valid
// after another one took its place.
class Config {
 public:
  Config() : Config(SolverConfig()) {}
  explicit Config(const SolverConfig& config);
  SolverConfig Get() const;

  std::vector<nb::object> fields;  // In the order of the visitor.
};

}  // namespace talweg::python
