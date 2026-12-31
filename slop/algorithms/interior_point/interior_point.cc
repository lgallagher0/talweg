#include "slop/algorithms/interior_point/interior_point.h"

#include "slop/algorithms/interior_point/barrier_handler.h"

namespace slop {

std::unique_ptr<ConstraintHandler> MakeBarrierHandler(
    const Barrier& options, const Tolerances& tolerances,
    const ProblemInfo& info, const std::vector<RowTreatment>& treatments) {
  return std::make_unique<BarrierHandler>(options, tolerances, info,
                                          treatments);
}

}  // namespace slop
