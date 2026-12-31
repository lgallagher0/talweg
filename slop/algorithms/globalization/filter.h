#pragma once

#include <memory>

#include "slop/solver/config.h"
#include "slop/solver/strategies.h"

namespace slop {

// The filter of Waechter and Biegler (2006), with their equation numbers:
//
// - If theta is small and the switching condition (19) holds, a step must lower
//   phi by Armijo's rule (20). Otherwise it must lower phi or theta by a share
//   of theta (18).
// - No step may be dominated by an entry of the filter. An accepted step that
//   did not satisfy both (19) and (20) adds the point it left (22).
// - MinStep is (23). Below it, restoration starts.
//
// Reset empties the filter and sets the limits of theta from `current`.
std::unique_ptr<StepAcceptance> MakeFilter(const Filter& options);

}  // namespace slop
