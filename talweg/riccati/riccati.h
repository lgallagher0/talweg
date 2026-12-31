#pragma once

#include <memory>

#include "talweg/linalg/kkt.h"

namespace talweg {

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
//   dual_regularization. Either way they are left out,
//   which solves consistent systems accurately whatever its value. If rows
//   contradict each other, SolveQuality::accurate is false.
// - If exact rows of stages need enormous controls, which ruins accuracy, it
//   factors again with a small D on them. Refinement removes its effect.
// - Provides gains().
std::unique_ptr<KktSolver> MakeRiccati();

}  // namespace talweg
