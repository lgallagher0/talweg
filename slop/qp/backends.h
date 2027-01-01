#pragma once

#include <memory>

#include "absl/status/statusor.h"
#include "slop/linalg/kkt.h"
#include "slop/qp/qp_backend.h"
#include "slop/solver/config.h"

namespace slop {

// Returns an error for kAuto.
absl::StatusOr<std::unique_ptr<QpBackend>> MakeQpBackend(QpBackendType backend);

// HiGHS.
absl::StatusOr<std::unique_ptr<QpBackend>> MakeLpBackend();

// The convex solvers.
//
// DAQP works on dense matrices, whatever the layout. H + diagonal has to be
// positive definite; it copes with singular ones, but less accurately.
std::unique_ptr<QpBackend> MakeDaqp();
// Dense or sparse, as the matrices are. Multipliers of inactive rows are small,
// not zero.
std::unique_ptr<QpBackend> MakePiqp();
// The interior-point method in interior_qp.cc, around a linear solver. With
// Riccati, it uses the stages. Slacks get at least `min_curvature`. Riccati
// needs 1e-5, LDL copes with 1e-9, which solves more QPs.
std::unique_ptr<QpBackend> MakeInteriorQp(std::unique_ptr<KktSolver> solver,
                                          double min_curvature = 1e-5);
// Null if HiGHS was left out of the build.
std::unique_ptr<QpBackend> MakeHighs();

}  // namespace slop
