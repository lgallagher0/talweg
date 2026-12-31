// A control problem described as one general problem. Internal.

#pragma once

#include "talweg/problem/ocp_problem.h"
#include "talweg/problem/structure.h"

namespace talweg {

// Everything about a valid `problem` that structure can say, in the order of
// OcpLayout. Derivative sources are left at their defaults.
NlpStructure FlattenStructure(const OcpProblem& problem);

// Reads the values of all bounds again. Everything else must be unchanged.
void FlattenBounds(const OcpProblem& problem, NlpStructure* structure);

}  // namespace talweg
