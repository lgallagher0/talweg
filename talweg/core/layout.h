// How the Jacobian and Hessian of a problem are structured.

#pragma once

#include <utility>
#include <variant>
#include <vector>

#include "talweg/core/types.h"

namespace talweg {

// Entries that can be nonzero, as (row, col), in any order. The order is kept:
// it is the order of MatrixRef::values(). An entry that is listed twice is the
// sum of both.
struct SparsityPattern {
  std::vector<std::pair<Index, Index>> nonzeros;
};

// Columns, and Hessian rows, count step coordinates in all three layouts.

struct DenseLayout {};

struct SparseLayout {
  SparsityPattern jacobian;
  SparsityPattern residual_jacobian;
  SparsityPattern hessian;  // Lower triangle.
  // Of the residuals' second derivatives, if they are supplied. Lower triangle.
  // Only entries where some row of the residual Jacobian has both variables.
  SparsityPattern residual_hessian = {};
};

struct StageSize {
  Index num_states = 0;  // Step size, not point size.
  Index num_controls = 0;
  Index num_constraints = 0;  // Excludes dynamics.
  Index num_residuals = 0;
};

// A problem with stages 0..N. Stage k couples to stage k+1 only through its
// dynamics rows, of which there are stages[k+1].num_states. The last stage has
// none.
//
// Variables: x_0, u_0, x_1, u_1, ..., x_N, u_N, parameters.
// Rows:      initial, dynamics_0, constraints_0, dynamics_1, constraints_1, ...
// Residuals: residuals_0, residuals_1, ...
struct OcpLayout {
  Index num_initial_rows = 0;  // Rows that fix the first state.
  Index num_parameters = 0;    // Shared by all stages.
  std::vector<StageSize> stages;
};

using MatrixLayout = std::variant<DenseLayout, SparseLayout, OcpLayout>;

// Where each stage's part of an OcpLayout starts.
struct StageOffsets {
  Index nx = 0;
  Index nu = 0;
  Index num_dynamics = 0;  // The next stage's nx, or 0 at the last stage.
  Index num_constraints = 0;
  Index num_residuals = 0;

  Index x = 0;            // First step coordinate of the state.
  Index u = 0;            // Always x + nx.
  Index dynamics = 0;     // First dynamics row.
  Index constraints = 0;  // First constraint row, always right after dynamics.
  Index residuals = 0;
};

struct OcpOffsets {
  explicit OcpOffsets(const OcpLayout& layout);

  std::vector<StageOffsets> stages;
  Index num_initial_rows = 0;
  Index num_parameters = 0;
  Index parameters = 0;  // First step coordinate of the parameters.
  Index num_steps = 0;   // Total step coordinates.
  Index num_rows = 0;
  Index num_residuals = 0;
};

}  // namespace talweg
