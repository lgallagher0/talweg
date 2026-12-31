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
// Our own, around a linear solver. With Riccati, it knows the stages.
std::unique_ptr<QpBackend> MakeInteriorQp(std::unique_ptr<KktSolver> solver);
// Null if HiGHS was left out of the build.
std::unique_ptr<QpBackend> MakeHighs();

}  // namespace slop
