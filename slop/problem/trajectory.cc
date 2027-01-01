#include "slop/problem/trajectory.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace slop {

Trajectory::Trajectory(OcpLayout layout, absl::Span<const Index> point_sizes,
                       std::vector<Index> initial_fixed, bool all_free) {
  eigen_assert(!all_free || initial_fixed.empty());
  eigen_assert(point_sizes.size() == layout.stages.size());
  eigen_assert(static_cast<Index>(initial_fixed.size()) ==
               layout.num_initial_rows);
  std::vector<StagePoints> stages;
  Index next = 0;
  for (size_t k = 0; k < point_sizes.size(); ++k) {
    const Index nx = point_sizes[k];
    const Index nu = layout.stages[k].num_controls;
    stages.push_back({next, nx, next + nx, nu});
    next += nx + nu;
  }
  x = Eigen::VectorXd::Zero(next + layout.num_parameters);
  OcpOffsets offsets(layout);
  shape_ = std::make_shared<const Shape>(
      Shape{.layout = std::move(layout),
            .offsets = std::move(offsets),
            .stages = std::move(stages),
            .initial_fixed = std::move(initial_fixed),
            .all_free = all_free});
}

void Trajectory::CopyStage(const Trajectory& from, Index k, Index to) {
  const auto copy = [](const Eigen::VectorXd& source, Index begin, Index size,
                       Eigen::VectorXd* out, Index out_begin, Index out_size,
                       bool clear) {
    if (size == out_size) {
      out->segment(out_begin, size) = source.segment(begin, size);
    } else if (clear) {
      out->segment(out_begin, out_size).setZero();
    }
  };
  const StagePoints& p = from.shape_->stages[k];
  const StagePoints& q = shape_->stages[to];
  copy(from.x, p.x, p.nx, &x, q.x, q.nx, false);
  copy(from.x, p.u, p.nu, &x, q.u, q.nu, false);
  const StageOffsets& s = from.offsets().stages[k];
  const StageOffsets& t = offsets().stages[to];
  if (lambda.size() > 0) {
    copy(from.lambda, s.dynamics, s.num_dynamics, &lambda, t.dynamics,
         t.num_dynamics, true);
    copy(from.lambda, s.constraints, s.num_constraints, &lambda, t.constraints,
         t.num_constraints, true);
  }
  if (z.size() > 0) {
    copy(from.z, s.x, s.nx, &z, t.x, t.nx, true);
    copy(from.z, s.u, s.nu, &z, t.u, t.nu, true);
  }
}

void Trajectory::ShiftHorizon() {
  const Index last = num_stages() - 1;
  if (last < 1) return;
  const std::vector<StagePoints>& points = shape_->stages;
  const std::vector<StageSize>& sizes = shape_->layout.stages;
  if (points[last - 1].nx != points[last].nx ||
      sizes[last - 1].num_states != sizes[last].num_states) {
    return;
  }
  bool uniform = true;
  for (Index k = 0; k + 1 < last; ++k) {
    const StageSize &a = sizes[k], &b = sizes[k + 1];
    uniform &= points[k].nx == points[k + 1].nx &&
               a.num_states == b.num_states &&
               a.num_controls == b.num_controls &&
               a.num_constraints == b.num_constraints &&
               a.num_residuals == b.num_residuals;
  }

  const Trajectory* from = this;
  Trajectory old;
  if (!uniform) {
    old = *this;
    from = &old;
    OcpLayout layout = shape_->layout;
    std::vector<Index> point_sizes;
    for (const StagePoints& p : points) point_sizes.push_back(p.nx);
    layout.stages.erase(layout.stages.begin());
    layout.stages.insert(layout.stages.end() - 1, sizes[last - 1]);
    point_sizes.erase(point_sizes.begin());
    point_sizes.insert(point_sizes.end() - 1, points[last - 1].nx);
    // Entries that were free stay free.
    std::vector<Index> fixed;
    for (Index i = 0; i < layout.stages[0].num_states; ++i) {
      if ((!shape_->all_free && i >= sizes[0].num_states) ||
          std::binary_search(shape_->initial_fixed.begin(),
                             shape_->initial_fixed.end(), i)) {
        fixed.push_back(i);
      }
    }
    layout.num_initial_rows = static_cast<Index>(fixed.size());
    *this = Trajectory(std::move(layout), point_sizes, std::move(fixed),
                       shape_->all_free);
    if (old.lambda.size() > 0) lambda.setZero(offsets().num_rows);
    if (old.z.size() > 0) z.setZero(offsets().num_steps);
    parameters() = old.parameters();
    if (z.size() > 0) z.tail(num_parameters()) = old.z.tail(num_parameters());
    barrier = old.barrier;
    // Penalties stay empty, since the row groups may have changed as well.
  }

  // The first state was held by a dynamics row, f - x_1, and by its bounds, and
  // now is by an initial row, x_0 - initial_state, alone.
  if (lambda.size() > 0) {
    const auto dynamics = from->dynamics_multipliers(0);
    for (size_t i = 0; i < shape_->initial_fixed.size(); ++i) {
      const Index j = shape_->initial_fixed[i];
      double& initial = lambda[static_cast<Index>(i)];
      initial = -dynamics[j];
      if (z.size() > 0) initial += from->state_bound_multipliers(1)[j];
    }
  }
  // In place this is safe, because it only reads later stages.
  for (Index k = 0; k + 1 < last; ++k) CopyStage(*from, k + 1, k);
  if (z.size() > 0) {
    for (const Index j : shape_->initial_fixed)
      z[offsets().stages[0].x + j] = 0;
  }
  if (from != this) {
    CopyStage(*from, last - 1, last - 1);
    CopyStage(*from, last, last);
  }
  state(last - 1) = from->state(last);
}

void Trajectory::CopyTo(Trajectory* to) const {
  if (lambda.size() > 0) {
    to->lambda.setZero(to->offsets().num_rows);
    if (offsets().num_initial_rows == to->offsets().num_initial_rows) {
      to->lambda.head(offsets().num_initial_rows) = initial_multipliers();
    }
  } else {
    to->lambda.resize(0);
  }
  if (z.size() > 0) {
    to->z.setZero(to->offsets().num_steps);
  } else {
    to->z.resize(0);
  }
  for (Index k = 0; k < std::min(num_stages(), to->num_stages()); ++k) {
    to->CopyStage(*this, k, k);
  }
  if (num_parameters() == to->num_parameters()) {
    to->parameters() = parameters();
    if (z.size() > 0) {
      to->z.tail(num_parameters()) = z.tail(num_parameters());
    }
  }
  to->barrier = barrier;
  to->penalties = penalties;
}

}  // namespace slop
