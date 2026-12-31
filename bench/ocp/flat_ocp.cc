#include "bench/ocp/flat_ocp.h"

#include <algorithm>
#include <utility>

namespace bench {
namespace {

// Marks the lower triangle of J' J.
void MarkSquare(const Pattern& jacobian, std::vector<char>* mask) {
  std::vector<std::vector<int>> columns_of(jacobian.rows);
  for (int e = 0; e < jacobian.nonzeros(); ++e) {
    columns_of[jacobian.row[e]].push_back(jacobian.col[e]);
  }
  for (const std::vector<int>& columns : columns_of) {
    for (int i : columns) {
      for (int j : columns) {
        if (i >= j) (*mask)[i + j * jacobian.cols] = 1;
      }
    }
  }
}

Pattern HessianPattern(const StageFunctions& f) {
  const int n = f.num_variables();
  std::vector<char> mask(n * n, 0);
  for (const CompiledFunction* part :
       {&f.cost_hessian, &f.dynamics_hessian, &f.constraints_hessian,
        &f.residuals_hessian}) {
    if (!*part) continue;
    const Pattern& pattern = part->output(0);
    for (int e = 0; e < pattern.nonzeros(); ++e) {
      mask[pattern.row[e] + pattern.col[e] * n] = 1;
    }
  }
  if (f.residuals_jacobian) MarkSquare(f.residuals_jacobian.output(1), &mask);
  Pattern out;
  out.rows = out.cols = n;
  for (int j = 0; j < n; ++j) {
    for (int i = j; i < n; ++i) {
      if (mask[i + j * n] == 0) continue;
      out.row.push_back(i);
      out.col.push_back(j);
    }
  }
  return out;
}

void Append(const double* values, int count, std::vector<double>* out) {
  out->insert(out->end(), values, values + count);
}

}  // namespace

FlatOcp::FlatOcp(std::shared_ptr<const CompiledOcp> ocp)
    : ocp_(std::move(ocp)) {
  const OcpProblemData& data = ocp_->data();
  const int np = data.num_parameters;
  size_t values = 1, residuals = 1, order = 1;
  for (int i = 0; i < data.num_kinds; ++i) {
    const StageFunctions& f = functions_.emplace_back(ocp_->functions(i));
    hessian_patterns_.push_back(HessianPattern(f));
    order = std::max<size_t>(order, f.num_variables());
    residuals = std::max<size_t>(residuals, f.num_residuals);
    for (const CompiledFunction* jacobian :
         {&f.dynamics_jacobian, &f.residuals_jacobian,
          &f.constraints_jacobian}) {
      if (!*jacobian) continue;
      values = std::max<size_t>(values, jacobian->output(1).nonzeros());
    }
  }
  values_.resize(std::max(values, order * order));
  stage_hessian_.resize(order * order);
  residuals_.resize(residuals);
  dense_.resize(residuals * order);

  variables_ = rows_ = {0};
  for (int k = 0; k <= data.horizon; ++k) {
    const StageFunctions& f = ocp_->stage(k);
    const int gaps = k < data.horizon ? ocp_->stage(k + 1).num_states : 0;
    variables_.push_back(variables_.back() + f.num_states + f.num_controls);
    rows_.push_back(rows_.back() + gaps + f.num_constraints);
    Append(data.x_lower + ocp_->x_offset(k), f.num_states, &x_lower_);
    Append(data.x_upper + ocp_->x_offset(k), f.num_states, &x_upper_);
    Append(data.x_guess + ocp_->x_offset(k), f.num_states, &x_start_);
    Append(data.u_lower + ocp_->u_offset(k), f.num_controls, &x_lower_);
    Append(data.u_upper + ocp_->u_offset(k), f.num_controls, &x_upper_);
    Append(data.u_guess + ocp_->u_offset(k), f.num_controls, &x_start_);
    c_lower_.resize(c_lower_.size() + gaps, 0.0);
    c_upper_.resize(c_upper_.size() + gaps, 0.0);
    Append(data.c_lower + ocp_->c_offset(k), f.num_constraints, &c_lower_);
    Append(data.c_upper + ocp_->c_offset(k), f.num_constraints, &c_upper_);
  }
  Append(data.p_lower, np, &x_lower_);
  Append(data.p_upper, np, &x_upper_);
  Append(data.p_guess, np, &x_start_);
  for (int i = 0; i < ocp_->stage(0).num_states; ++i) {
    if (data.initial_free[i] != 0) continue;
    x_lower_[i] = x_upper_[i] = data.initial_state[i];
  }

  for (int k = 0; k <= data.horizon; ++k) {
    const StageFunctions& f = ocp_->stage(k);
    const auto add_block = [&](const Pattern& pattern, int row) {
      for (int e = 0; e < pattern.nonzeros(); ++e) {
        jacobian_rows_.push_back(row + pattern.row[e]);
        jacobian_cols_.push_back(Column(k, pattern.col[e]));
      }
    };
    if (k < data.horizon) {
      add_block(f.dynamics_jacobian.output(1), gap_offset(k));
      for (int i = 0; i < ocp_->stage(k + 1).num_states; ++i) {
        jacobian_rows_.push_back(gap_offset(k) + i);
        jacobian_cols_.push_back(state_offset(k + 1) + i);
      }
    }
    if (f.constraints_jacobian) {
      add_block(f.constraints_jacobian.output(1), constraint_offset(k));
    }
    const Pattern& hessian = hessian_patterns_[ocp_->kind(k)];
    for (int e = 0; e < hessian.nonzeros(); ++e) {
      hessian_rows_.push_back(Column(k, hessian.row[e]));
      hessian_cols_.push_back(Column(k, hessian.col[e]));
    }
  }
}

int FlatOcp::Column(int k, int local) const {
  const StageFunctions& f = ocp_->stage(k);
  const int own = f.num_states + f.num_controls;
  return local < own ? state_offset(k) + local
                     : parameter_offset() + local - own;
}

double FlatOcp::Objective(const double* x) {
  ScopedTimer timer(&evaluation_seconds_);
  ++counts_.objective;
  const double* p = x + parameter_offset();
  double total = 0.0;
  for (int k = 0; k <= ocp_->horizon(); ++k) {
    StageFunctions& f = functions(k);
    const double* state = x + state_offset(k);
    const double* control = x + control_offset(k);
    if (f.residuals) {
      f.residuals(k, state, control, p, nullptr, residuals_.data());
      for (int i = 0; i < f.num_residuals; ++i) {
        total += 0.5 * residuals_[i] * residuals_[i];
      }
    }
    if (f.cost) {
      double cost = 0.0;
      f.cost(k, state, control, p, nullptr, &cost);
      total += cost;
    }
  }
  return total;
}

void FlatOcp::Gradient(const double* x, double* gradient) {
  ScopedTimer timer(&evaluation_seconds_);
  ++counts_.gradient;
  std::fill_n(gradient, num_variables(), 0.0);
  const double* p = x + parameter_offset();
  for (int k = 0; k <= ocp_->horizon(); ++k) {
    StageFunctions& f = functions(k);
    const double* state = x + state_offset(k);
    const double* control = x + control_offset(k);
    if (f.residuals_jacobian) {
      f.residuals_jacobian(k, state, control, p, nullptr, residuals_.data(),
                           values_.data());
      const Pattern& pattern = f.residuals_jacobian.output(1);
      for (int e = 0; e < pattern.nonzeros(); ++e) {
        gradient[Column(k, pattern.col[e])] +=
            values_[e] * residuals_[pattern.row[e]];
      }
    }
    if (f.cost_gradient) {
      double cost = 0.0;
      f.cost_gradient(k, state, control, p, nullptr, &cost, values_.data());
      for (int i = 0; i < f.num_variables(); ++i) {
        gradient[Column(k, i)] += values_[i];
      }
    }
  }
}

void FlatOcp::Constraints(const double* x, double* c) {
  ScopedTimer timer(&evaluation_seconds_);
  ++counts_.constraints;
  const double* p = x + parameter_offset();
  for (int k = 0; k <= ocp_->horizon(); ++k) {
    StageFunctions& f = functions(k);
    const double* state = x + state_offset(k);
    const double* control = x + control_offset(k);
    if (k < ocp_->horizon()) {
      double* gap = c + gap_offset(k);
      const double* next = x + state_offset(k + 1);
      f.dynamics(k, state, control, p, nullptr, gap);
      const int size = ocp_->stage(k + 1).num_states;
      for (int i = 0; i < size; ++i) gap[i] -= next[i];
    }
    if (f.constraints) {
      f.constraints(k, state, control, p, nullptr, c + constraint_offset(k));
    }
  }
}

void FlatOcp::Jacobian(const double* x, double* values) {
  ScopedTimer timer(&evaluation_seconds_);
  ++counts_.jacobian;
  const double* p = x + parameter_offset();
  for (int k = 0; k <= ocp_->horizon(); ++k) {
    StageFunctions& f = functions(k);
    const double* state = x + state_offset(k);
    const double* control = x + control_offset(k);
    if (k < ocp_->horizon()) {
      f.dynamics_jacobian(k, state, control, p, nullptr, nullptr, values);
      values += f.dynamics_jacobian.output(1).nonzeros();
      values = std::fill_n(values, ocp_->stage(k + 1).num_states, -1.0);
    }
    if (f.constraints_jacobian) {
      f.constraints_jacobian(k, state, control, p, nullptr, nullptr, values);
      values += f.constraints_jacobian.output(1).nonzeros();
    }
  }
}

void FlatOcp::LagrangianHessian(const double* x, double objective_factor,
                                const double* lambda, double* values) {
  ScopedTimer timer(&evaluation_seconds_);
  ++counts_.hessian;
  for (int k = 0; k <= ocp_->horizon(); ++k) {
    StageHessian(k, objective_factor, x + state_offset(k),
                 x + control_offset(k), x + parameter_offset(),
                 lambda + gap_offset(k), lambda + constraint_offset(k),
                 stage_hessian_.data());
    const Pattern& pattern = hessian_patterns_[ocp_->kind(k)];
    for (int e = 0; e < pattern.nonzeros(); ++e) {
      *values++ =
          stage_hessian_[pattern.row[e] + pattern.col[e] * pattern.rows];
    }
  }
}

void FlatOcp::StageHessian(int k, double objective_factor, const double* x,
                           const double* u, const double* p,
                           const double* dynamics_multipliers,
                           const double* constraint_multipliers,
                           double* hessian) {
  StageFunctions& f = functions(k);
  const int n = f.num_variables();
  std::fill_n(hessian, n * n, 0.0);
  const auto add = [&](CompiledFunction& part, const double* weights,
                       double scale) {
    if (!part || part.output(0).nonzeros() == 0) return;
    part(k, x, u, p, weights, values_.data());
    AddToDense(part.output(0), values_.data(), scale, hessian, n);
  };
  if (objective_factor != 0.0) {
    add(f.cost_hessian, nullptr, objective_factor);
    if (f.residuals_jacobian) {
      f.residuals_jacobian(k, x, u, p, nullptr, residuals_.data(),
                           values_.data());
      const Pattern& jacobian = f.residuals_jacobian.output(1);
      const int rows = jacobian.rows;
      std::fill_n(dense_.begin(), rows * n, 0.0);
      AddToDense(jacobian, values_.data(), 1.0, dense_.data(), rows);
      for (int e = 0; e < jacobian.nonzeros(); ++e) {
        const int column = jacobian.col[e];
        const double scaled = objective_factor * values_[e];
        const double* row = dense_.data() + jacobian.row[e];
        for (int i = column; i < n; ++i) {
          hessian[i + column * n] += scaled * row[i * rows];
        }
      }
      if (!gauss_newton_) {
        add(f.residuals_hessian, residuals_.data(), objective_factor);
      }
    }
  }
  if (dynamics_multipliers != nullptr) {
    add(f.dynamics_hessian, dynamics_multipliers, 1.0);
  }
  if (constraint_multipliers != nullptr) {
    add(f.constraints_hessian, constraint_multipliers, 1.0);
  }
}

}  // namespace bench
