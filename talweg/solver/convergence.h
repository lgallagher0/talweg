#pragma once

#include "talweg/core/types.h"
#include "talweg/problem/problem_info.h"
#include "talweg/solver/config.h"
#include "talweg/solver/iterate.h"
#include "talweg/solver/results.h"

namespace talweg {

// Tests the original problem, after undoing the scaling. `gradient` is
// grad f + J' lambda + z_upper - z_lower, scaled.
//
// - Fixed variables have no stationarity condition: their multiplier takes up
//   the rest.
// - Rows count with their distance to [row_lower, row_upper], never with r, so
//   slacks play no part. Free rows count towards the primal residual only.
// - Complementarity uses lambda and z_upper - z_lower, each times the distance
//   to the bound that its sign points to. A multiplier that points to an
//   infinite bound counts as itself.
// - A soft row does not count towards the primal residual. With v its signed
//   violation and w its weight, an L2 row adds |lambda - w v| to the dual
//   residual. An L1 row adds max(0, |lambda| - w) there, and |w v - lambda |v||
//   to complementarity if it is violated.
KktResiduals ComputeResiduals(const ProblemInfo& info, const Point& point,
                              const ConstVectorRef& gradient);

// The largest residual relative to its tolerance or cap. Converged if this is
// at most 1. NaN if any residual is.
double RelativeError(const KktResiduals& residuals,
                     const Tolerances& tolerances);

// Every tolerance and cap, times `factor`.
bool Passes(const KktResiduals& residuals, const Tolerances& tolerances,
            double factor = 1.0);

// Whether the point violates its constraints, and no small step reduces the
// violation: with v the violations over their maximum norm, J' v is almost zero
// for all variables that are not held by a bound or by a given initial state.
// False outside the bounds of variables. In the user's units, and for steps of
// typical size.
bool IsInfeasibleStationary(const ProblemInfo& info, const Point& point,
                            const Derivatives& derivatives,
                            const KktResiduals& residuals,
                            const Tolerances& tolerances);

// Whether the initial rows of a control problem hold. True without any.
bool HasInitialState(const ProblemInfo& info, const Point& point,
                     double tolerance);

// Whether an initial row holds this step coordinate. If the row is satisfied,
// that fixes the coordinate like equal bounds do.
bool IsInitialCoordinate(const ProblemInfo& info, Index j);

}  // namespace talweg
