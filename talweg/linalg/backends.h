// The linear solvers of talweg/linalg. They return an error only for kAuto. All
// of them support pinned variables, inactive rows and diagonals. Sparse solvers
// support low_rank only through WithLowRank.
//
// Sparse layouts with up to about 60 variables and rows are solved faster by
// the dense backends.

#pragma once

#include <memory>

#include "absl/status/statusor.h"
#include "talweg/core/thread_pool.h"
#include "talweg/linalg/kkt.h"
#include "talweg/solver/config.h"

namespace talweg {

// `backend` is not kAuto.
//
//   kDense   Any layout.
//   kMumps   Sparse and OCP layouts. Safe on several threads, one at a time.
//
// Both find the exact inertia unless the matrix is within roundoff of
// a singular one. They then return kSingular if they cannot tell.
// kMumps switches to a slower factorization, and allocates, when more rows
// with tiny D than variables make the usual one inaccurate.
absl::StatusOr<std::unique_ptr<KktSolver>> MakeLdl(LdlBackend backend);

// Folds every row into the Hessian, so it needs a system without kExact rows,
// or a dual_regularization. Rows with a tiny D drown the Hessian in roundoff,
// and it then returns kWrongInertia for safety. LDL handles those.
//
// kDense accepts any layout, kSparse sparse and OCP ones.
//
// kSchur is for sparse layouts with many small blocks of variables that are not
// linked to each other, such as the points of a bundle adjustment, and finds
// them by itself. Blocks linked by a row, such as a known distance between two
// points, are kept in the reduced system. It accepts every kind of row, solves
// with LDL if some remain in the reduced system. With stiff or exact rows it
// reports kSingular and kWrongInertia as LDL does, and without them as Cholesky
// does. It eliminates blocks on the threads of `pool`, if there is one, with
// the same results for any number of them.
absl::StatusOr<std::unique_ptr<KktSolver>> MakeCholesky(
    CholeskyBackend backend, ThreadPool* pool = nullptr);

// Adds support for low_rank to any solver, by solving for its columns as extra
// right-hand sides. The rest of the matrix must be regular: singular systems
// that low_rank would repair are reported as kSingular. Returns `solver` itself
// if it needs no help.
std::unique_ptr<KktSolver> WithLowRank(std::unique_ptr<KktSolver> solver);

}  // namespace talweg
