#include "python/src/common.h"
#include "talweg/core/version.h"

NB_MODULE(_talweg, m) {
  // A function from Python can refer to the solver that owns it, which Python's
  // garbage collector cannot see. Such solvers live until the program ends, and
  // nanobind would print a list of them.
  nanobind::set_leak_warnings(false);
  const absl::string_view version = talweg::Version();
  m.attr("__version__") = nanobind::str(version.data(), version.size());
  talweg::python::BindConfig(m);
  talweg::python::BindTerms(m);
  talweg::python::BindProblems(m);
  talweg::python::BindSolver(m);
}
