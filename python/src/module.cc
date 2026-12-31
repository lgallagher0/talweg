#include "python/src/common.h"
#include "slop/core/version.h"

NB_MODULE(_slop, m) {
  // A function from Python can refer to the solver that owns it, which Python's
  // garbage collector cannot see. Such solvers live until the program ends, and
  // nanobind would print a list of them.
  nanobind::set_leak_warnings(false);
  const absl::string_view version = slop::Version();
  m.attr("__version__") = nanobind::str(version.data(), version.size());
  slop::python::BindConfig(m);
  slop::python::BindTerms(m);
  slop::python::BindProblems(m);
  slop::python::BindSolver(m);
}
