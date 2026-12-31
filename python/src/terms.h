#pragma once

#include <memory>
#include <string>

#include "python/src/common.h"
#include "talweg/problem/terms.h"

namespace talweg::python {

class Function;

// Something to add to a builder or a phase. A function from Python fits both
// kinds of problem, as one in Autodiff does. The result of Integrate has only
// `stage`.
class Term {
 public:
  explicit Term(std::shared_ptr<const Function> function)
      : function_(std::move(function)) {}
  explicit Term(std::shared_ptr<const StageTerm> stage)
      : stage_(std::move(stage)) {}

  // `name` is what an exception says it comes from.
  std::shared_ptr<const StageTerm> ForStage(const std::string& name) const;
  std::shared_ptr<const BlockTerm> ForBlocks(const std::string& name) const;

 private:
  std::shared_ptr<const Function> function_;
  std::shared_ptr<const StageTerm> stage_;
};

}  // namespace talweg::python
