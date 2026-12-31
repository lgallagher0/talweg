#include "talweg/riccati/random_ocp_test_util.h"

#include <cmath>

#include "talweg/core/random_test_util.h"

namespace talweg::riccati {

double RandomOcp::Uniform(double low, double high) {
  return UniformReal(low, high)(rng);
}

int RandomOcp::Integer(int low, int high) {
  return UniformInt<int>(low, high)(rng);
}

Eigen::MatrixXd RandomOcp::RandomMatrix(Index rows, Index cols) {
  return Eigen::MatrixXd::NullaryExpr(rows, cols,
                                      [this] { return Uniform(-1.0, 1.0); });
}

RandomOcp::RandomOcp(const RandomOcpOptions& options, unsigned seed)
    : rng(seed) {
  using NextState = RandomOcpOptions::NextState;
  const auto size = [&](int low, int high) {
    return options.uniform ? high : Integer(low, high);
  };
  for (int k = 0; k < options.num_stages; ++k) {
    StageSize stage;
    stage.num_states = size(1, options.max_states);
    stage.num_controls = k + 1 == options.num_stages && options.uniform
                             ? 0
                             : size(0, options.max_controls);
    stage.num_constraints = size(0, options.max_constraints);
    layout.stages.push_back(stage);
  }
  layout.num_parameters = size(0, options.max_parameters);
  const Index nx0 = layout.stages[0].num_states;
  std::vector<Index> fixed;
  for (Index i = 0; i < nx0; ++i) {
    if (options.fixed_initial < 0.0 || Chance(options.fixed_initial)) {
      fixed.push_back(i);
    }
  }
  layout.num_initial_rows = static_cast<Index>(fixed.size());

  offsets = std::make_shared<OcpOffsets>(layout);
  hessian = StoredMatrix::OcpHessian(offsets);
  jacobian = StoredMatrix::OcpJacobian(offsets);
  system.hessian = options.with_hessian ? &hessian : nullptr;
  system.jacobian = &jacobian;
  system.Reset();

  const Index np = layout.num_parameters;
  for (size_t i = 0; i < fixed.size(); ++i) {
    jacobian.initial()(static_cast<Index>(i), fixed[i]) = 1.0;
  }
  const auto random_d = [&] {
    return std::pow(10.0, Uniform(-options.d_spread, options.d_spread));
  };
  for (int k = 0; k < options.num_stages; ++k) {
    const StageOffsets& s = offsets->stages[k];
    const Index n = s.nx + s.nu;
    const bool skip_parameters = Chance(options.skip_parameters);
    auto h = hessian.stage(k);
    // Rank deficient, so that min_curvature matters.
    const Eigen::MatrixXd root = RandomMatrix(n + np, (n + np + 1) / 2);
    h = root * root.transpose();
    h.diagonal().array() += options.min_curvature;
    // Must never be read.
    h.triangularView<Eigen::StrictlyUpper>().setConstant(1e30);
    auto j = jacobian.stage(k);
    j = RandomMatrix(j.rows(), j.cols());
    if (options.zeros > 0.0) {
      for (Index c = 0; c < j.cols(); ++c) {
        for (Index r = 0; r < j.rows(); ++r) {
          const Index i = r - s.num_dynamics;
          const bool keep = i >= 0 && c == (s.nx + i) % n;
          if (!keep && Chance(options.zeros)) j(r, c) = 0.0;
        }
      }
    }
    if (skip_parameters) {
      h.bottomRows(np).leftCols(n).setZero();
      h.bottomRightCorner(np, np).triangularView<Eigen::Lower>().setZero();
      j.rightCols(np).setZero();
    }
    for (Index i = 0; i < s.num_constraints; ++i) {
      const Index row = s.constraints + i;
      const RowKind kind = options.row_kinds[Integer(
          0, static_cast<int>(options.row_kinds.size()) - 1)];
      system.kinds[row] = kind;
      if (kind != RowKind::kExact) system.d[row] = random_d();
      if (kind == RowKind::kExact && Chance(options.state_only)) {
        j.row(s.num_dynamics + i).tail(s.nu + np).setZero();
      }
    }
    for (Index i = 0; i < s.num_dynamics; ++i) {
      if (!Chance(options.regularized_dynamics)) continue;
      system.kinds[s.dynamics + i] = RowKind::kRegularized;
      system.d[s.dynamics + i] = random_d();
    }
    auto next = jacobian.next_state(k);
    next = -Eigen::MatrixXd::Identity(next.rows(), next.cols());
    if (options.next_state == NextState::kDiagonal) {
      for (Index i = 0; i < next.rows(); ++i) next(i, i) = -Uniform(0.3, 3.0);
    } else if (options.next_state == NextState::kGeneral) {
      next += 0.4 * RandomMatrix(next.rows(), next.cols());
    }
  }
  for (Index i = 0; i < system.diagonal.size(); ++i) {
    system.diagonal[i] = Uniform(0.0, 0.5);
  }
  if (options.pinned > 0.0) {
    system.pinned.assign(system.num_steps(), 0);
    for (unsigned char& pinned : system.pinned) pinned = Chance(options.pinned);
  }
}

}  // namespace talweg::riccati
