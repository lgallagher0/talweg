// Combinations that are benchmarked and recommended. Each is defined in the
// presets.cc of its family, under talweg/algorithms.

#pragma once

#include "talweg/solver/config.h"

namespace talweg::presets {

// solver. Newton's method with a line search on a merit function. No
// inequalities, not even bounds. The simplest preset, and a baseline.
SolverConfig Newton();

// algorithms/interior_point. Like IPOPT and FATROP. Works on any layout, and
// uses Riccati on an OCP layout. For penalized equations, as in SIP, change
// `equalities`, `dynamics` and `acceptance`.
SolverConfig InteriorPoint();

// algorithms/augmented_lagrangian
//
// Like Ceres, and takes constraints, which are penalized with multipliers. They
// cost nothing where there are none. Equations can also hold in every step:
// `config.equalities = Exact{}`. That often takes fewer iterations, but fails
// more often: 17 of 22 small test problems instead of 20.
SolverConfig LevenbergMarquardt();
SolverConfig ProximalAl();  // Like ProxDDP in Aligator.

// algorithms/sqp
SolverConfig FilterSqp();  // Convexified, with an equality step.
SolverConfig FunnelSqp();
// The next two need HiGHS. Slp uses no curvature, so it is for problems whose
// solution is a vertex: as many active constraints as variables. It solves 123
// of our 223 small tuning problems, and FilterSqp 217. Slqp follows the LP with
// a step on its active set that uses the exact Hessian.
SolverConfig Slp();
SolverConfig Slqp();

// algorithms/ddp. Needs an OcpProblem. Constraints are penalized, with
// multipliers. The other well-known variants are one line away:
//
//   iLQR             config.curvature = GaussNewton{};
//   FDDP             config.step = NonlinearRollout{
//                        .close_gaps_gradually = true};
//   exact equations  config.equalities = Exact{};
SolverConfig Ddp();

}  // namespace talweg::presets
