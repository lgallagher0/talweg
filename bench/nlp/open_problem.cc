#include "bench/nlp/cutest/cutest_problem.h"
#include "bench/nlp/nlp_problem.h"
#include "bench/nlp/opf/opf_problem.h"

namespace bench {

std::unique_ptr<NlpProblem> OpenProblem(const std::string& name,
                                        std::string* error) {
  if (name.rfind("opf_", 0) == 0) return OpfProblem::Open(name, error);
  return CutestProblem::Open(name, error);
}

}  // namespace bench
