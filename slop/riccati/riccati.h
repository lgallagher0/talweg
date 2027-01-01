#pragma once

#include <memory>

#include "slop/linalg/kkt.h"

namespace slop {

// Solves a KktSystem with an OCP layout by backward and forward recursion.
//
// - Reads the stage blocks of the matrices, described in stored_matrix.h. The
//   next state's Jacobian may be any invertible matrix, but -I and diagonal
//   ones are faster.
// - Rows can be of any kind, except that dynamics rows cannot be kInactive.
// - kOk means that every reduced control Hessian, the first state's and the
//   parameters' Schur complement are positive definite, which is equivalent to
//   the right inertia. If one is not, the answer is kWrongInertia, even if
//   rows are dependent too. It reports no inertia.
// - Exact rows that depend on others give kSingular, or kOk with any positive
//   dual_regularization. Either way they are left out, which solves consistent
//   systems accurately whatever its value. If rows contradict each other,
//   SolveQuality::accurate is false.
// - Exact rows and pinned states that need enormous controls can make the
//   inertia look wrong through roundoff, or the solution inaccurate. If either
//   happens and the cost to go has grown by more than 1e10, the system is
//   factored again with a small D on the exact rows and pinned states of
//   stages. Refinement removes its effect.
// - Provides gains(), also for pinned states: how the controls react if the
//   state is not where it is pinned. After a second factorization they are
//   those of the system with the small D.
std::unique_ptr<KktSolver> MakeRiccati();

}  // namespace slop
