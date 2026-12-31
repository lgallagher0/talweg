#pragma once

#include <memory>
#include <optional>
#include <string>

#include "absl/status/statusor.h"
#include "slop/core/stored_matrix.h"
#include "slop/linalg/kkt.h"
#include "slop/qp/qp_backend.h"

namespace slop {

// A subproblem that SubproblemView::Write saved. One of kkt and qp is set. They
// point into this object, which therefore cannot be copied or moved.
struct SavedSubproblem {
  SavedSubproblem() = default;
  SavedSubproblem(const SavedSubproblem&) = delete;
  SavedSubproblem& operator=(const SavedSubproblem&) = delete;

  std::optional<KktSystem> kkt;
  Eigen::VectorXd rhs;  // With kkt.
  std::optional<QpProblem> qp;

  StoredMatrix hessian;
  StoredMatrix jacobian;  // Or the matrix A of a QP.
  LowRankUpdate low_rank;
};

// Matrices keep their layout, and every number its exact value.
absl::StatusOr<std::unique_ptr<SavedSubproblem>> ReadSubproblem(
    const std::string& path);

}  // namespace slop
