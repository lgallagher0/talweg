#include "talweg/solver/scaling.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace talweg {

void NoScaleFactors(const ProblemInfo& info, ScaleFactors* result) {
  result->objective = 1.0;
  result->groups.setOnes(static_cast<Index>(info.groups.size()));
  result->steps.setOnes(info.num_steps);
}

void UserScaleFactors(const UserScaling& scaling, const ProblemInfo& info,
                      ScaleFactors* result) {
  NoScaleFactors(info, result);
  result->objective = 1.0 / scaling.objective;
  for (size_t g = 0; g < info.groups.size(); ++g) {
    const auto found = scaling.constraints.find(info.groups[g].name);
    if (found != scaling.constraints.end()) {
      result->groups[g] = 1.0 / found->second;
    }
  }
  for (size_t j = 0; j < scaling.variables.size(); ++j) {
    result->steps[j] = scaling.variables[j];
  }
}

void GradientScaleFactors(const GradientScaling& scaling,
                          const ProblemInfo& info,
                          const Derivatives& derivatives,
                          ScaleFactors* result) {
  NoScaleFactors(info, result);
  double gradient = 0.0;
  // At first, the largest entry of each group's Jacobian.
  Eigen::VectorXd& groups = result->groups;
  groups.setZero();
  const StoredMatrix& jacobian = derivatives.jacobian;
  const auto visit = [&](Index row, double value) {
    double& entry = groups[info.row_group[row]];
    entry = std::max(entry, std::abs(value));
  };
  for (Index j = 0; j < info.num_steps; ++j) {
    if (info.fixed[j]) continue;
    gradient = std::max(gradient, std::abs(derivatives.gradient[j]));
    if (jacobian.is_ocp()) continue;
    if (jacobian.is_dense()) {
      for (Index i = 0; i < info.num_rows; ++i)
        visit(i, jacobian.dense()(i, j));
      continue;
    }
    const SparseIndex& index = jacobian.index();
    for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
      visit(index.row[p], jacobian.values()[index.position[p]]);
    }
  }
  if (jacobian.is_ocp()) {  // Without its index, which takes long to make.
    const auto visit_block = [&](const StoredMatrix::ConstDenseMap& block,
                                 Index row, const auto& column) {
      for (Index j = 0; j < block.cols(); ++j) {
        if (info.fixed[column(j)]) continue;
        for (Index i = 0; i < block.rows(); ++i) visit(row + i, block(i, j));
      }
    };
    const std::vector<StageOffsets>& stages = jacobian.ocp().stages;
    visit_block(jacobian.initial(), 0, [](Index j) { return j; });
    for (size_t k = 0; k < stages.size(); ++k) {
      const StageOffsets& s = stages[k];
      visit_block(jacobian.stage(k), s.dynamics, [&](Index j) {
        const Index n = s.nx + s.nu;
        return j < n ? s.x + j : jacobian.ocp().parameters + j - n;
      });
      if (s.num_dynamics == 0) continue;
      visit_block(jacobian.next_state(k), s.dynamics,
                  [&](Index j) { return stages[k + 1].x + j; });
    }
  }
  const auto factor = [&scaling](double size) {
    constexpr double kMinFactor = 1e-8;
    if (size <= scaling.max_gradient) return 1.0;
    return std::max(kMinFactor, scaling.max_gradient / size);
  };
  result->objective = factor(gradient);
  for (double& group : groups) group = factor(group);
}

}  // namespace talweg
