#include "talweg/problem/flat_ocp.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace talweg {

NlpStructure FlattenStructure(const OcpProblem& problem) {
  NlpStructure flat;
  std::vector<std::shared_ptr<const Manifold>> parts;
  const auto add_equalities = [&](const char* name, Index size) {
    flat.constraints.push_back({.name = name,
                                .lower = Eigen::VectorXd::Zero(size),
                                .upper = Eigen::VectorXd::Zero(size),
                                .soft = {}});
  };
  add_equalities("initial state",
                 static_cast<Index>(problem.initial_fixed().size()));
  bool euclidean = true;
  for (Index k = 0; k < problem.num_stages(); ++k) {
    const StageStructure& s = problem.stage(k).structure();
    parts.push_back(s.state);
    parts.push_back(Euclidean(s.num_controls));
    euclidean = euclidean && s.state->is_euclidean();
    flat.num_variables += s.state->point_size() + s.num_controls;
    if (s.next_state != nullptr) {
      add_equalities("dynamics", s.next_state->tangent_size());
    }
    flat.constraints.insert(flat.constraints.end(), s.constraints.begin(),
                            s.constraints.end());
    for (ResidualGroup group : s.residuals) {
      if (!group.hessian.has_value()) group.hessian = s.residual_hessian;
      flat.residuals.push_back(std::move(group));
    }
  }
  // Whoever uses this has dealt with the sources.
  for (ConstraintGroup& group : flat.constraints) {
    group.jacobian.reset();
    group.hessian.reset();
  }
  for (ResidualGroup& group : flat.residuals) {
    group.jacobian.reset();
    if (group.hessian.has_value()) group.hessian = DerivativeSource::kAnalytic;
  }
  parts.push_back(Euclidean(problem.num_parameters()));
  flat.num_variables += problem.num_parameters();
  if (!euclidean) flat.manifold = Product(std::move(parts));
  flat.layout = problem.layout();
  flat.x_lower.setConstant(flat.num_variables, -kInfinity);
  flat.x_upper.setConstant(flat.num_variables, kInfinity);
  FlattenBounds(problem, &flat);
  return flat;
}

void FlattenBounds(const OcpProblem& problem, NlpStructure* flat) {
  Index point = 0;
  size_t group = 1;  // After the initial rows.
  const auto copy = [&](const Eigen::VectorXd& lower,
                        const Eigen::VectorXd& upper, Index size) {
    auto low = flat->x_lower.segment(point, size);
    auto high = flat->x_upper.segment(point, size);
    low.setConstant(-kInfinity);
    high.setConstant(kInfinity);
    if (lower.size() > 0) low = lower;
    if (upper.size() > 0) high = upper;
    point += size;
  };
  for (Index k = 0; k < problem.num_stages(); ++k) {
    const StageStructure& s = problem.stage(k).structure();
    copy(s.x_lower, s.x_upper, s.state->point_size());
    copy(s.u_lower, s.u_upper, s.num_controls);
    if (s.next_state != nullptr) ++group;
    for (const ConstraintGroup& constraint : s.constraints) {
      flat->constraints[group].lower = constraint.lower;
      flat->constraints[group].upper = constraint.upper;
      ++group;
    }
  }
  const Index p = problem.num_parameters();
  copy(problem.parameter_bounds().lower.Expand(p),
       problem.parameter_bounds().upper.Expand(p), p);

  // Fixed entries of the first state ignore their bounds.
  const Manifold& first = *problem.stage(0).structure().state;
  const std::vector<Index>& fixed = problem.initial_fixed();
  for (Index i = 0; i < first.point_size(); ++i) {
    const std::optional<Index> step = first.FlatCoordinate(i);
    if (step.has_value() &&
        std::binary_search(fixed.begin(), fixed.end(), *step)) {
      flat->x_lower[i] = -kInfinity;
      flat->x_upper[i] = kInfinity;
    }
  }
}

}  // namespace talweg
