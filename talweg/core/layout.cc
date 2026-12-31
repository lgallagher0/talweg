#include "talweg/core/layout.h"

#include <cstddef>

namespace talweg {

OcpOffsets::OcpOffsets(const OcpLayout& layout)
    : num_initial_rows(layout.num_initial_rows),
      num_parameters(layout.num_parameters) {
  Index step = 0;
  Index row = num_initial_rows;
  Index residual = 0;
  stages.reserve(layout.stages.size());
  for (size_t k = 0; k < layout.stages.size(); ++k) {
    const StageSize& size = layout.stages[k];
    StageOffsets s;
    s.nx = size.num_states;
    s.nu = size.num_controls;
    s.num_dynamics =
        k + 1 < layout.stages.size() ? layout.stages[k + 1].num_states : 0;
    s.num_constraints = size.num_constraints;
    s.num_residuals = size.num_residuals;
    s.x = step;
    s.u = step + s.nx;
    s.dynamics = row;
    s.constraints = row + s.num_dynamics;
    s.residuals = residual;
    step += s.nx + s.nu;
    row += s.num_dynamics + s.num_constraints;
    residual += s.num_residuals;
    stages.push_back(s);
  }
  parameters = step;
  num_steps = step + num_parameters;
  num_rows = row;
  num_residuals = residual;
}

}  // namespace talweg
