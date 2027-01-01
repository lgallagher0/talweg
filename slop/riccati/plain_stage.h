// The recursion for the stages that take most of the time in most problems:
// bounds and barrier rows only, exact dynamics with -I for the next state, no
// parameters, and nothing pinned or left over. Common sizes get their own code.

#pragma once

#include "slop/riccati/kernels.h"

namespace slop::riccati {

struct PlainStage {
  Index nx = 0;
  Index nu = 0;
  bool last = false;  // Otherwise the next stage has nx states too.

  // The user's matrices, over [x, u].
  const double* hessian = nullptr;  // Null means zero.
  Index hessian_stride = 0;
  const double* jacobian = nullptr;  // The dynamics, then the constraints.
  Index jacobian_stride = 0;
  const double* diagonal = nullptr;  // Over [x, u].

  // The rows that are folded into the Hessian, as rows of `jacobian`.
  const int* rows = nullptr;
  Index num_rows = 0;
  Index num_constraints = 0;  // All of them, with those that are left out.
  const double* d = nullptr;  // By row of `jacobian`.

  // Factors.
  const double* p_next = nullptr;  // nx x nx.
  double* l = nullptr;             // (nu + nx) x nu.
  double* p = nullptr;             // nx x nx, both triangles.
  // Vectors that a solve keeps.
  double* q_next = nullptr;  // nx.
  double* by_row = nullptr;  // Work space, by row of `jacobian`.
  double* w = nullptr;       // nu.
};

struct PlainStageMethods {
  // `work` has room for PlainStageWorkSize() numbers.
  PivotStatus (*factor)(const PlainStage& stage, double* work);
  // `rhs` holds this stage's [r_x, r_u, r_x of the next stage], and `rows` its
  // rows. Needs q_next, and writes q.
  void (*backward)(const PlainStage& stage, const double* rhs,
                   const double* rows, double* q);
  // Replaces both by the solution. Needs dx of this stage in place, and writes
  // u, the multipliers and dx of the next stage.
  void (*forward)(const PlainStage& stage, double* v, double* rows);
};

Index PlainStageWorkSize(Index nx, Index nu, Index num_rows);

// The fastest ones for these sizes.
PlainStageMethods GetPlainStageMethods(Index nx, Index nu);

}  // namespace slop::riccati
