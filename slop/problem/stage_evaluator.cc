#include "slop/problem/stage_evaluator.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <variant>

namespace slop {
namespace {

// Most stages are small, and there are many of them. Then Eigen's loops over
// blocks and the C library's functions take longer to start than to run, so the
// work done for every stage is written as plain loops. They copy sizes and
// pointers out of members first: a loop that writes numbers has to read a
// member again for every entry.

bool SameBits(const double* a, const double* b, Index size) {
  for (Index i = 0; i < size; ++i) {
    if (std::bit_cast<uint64_t>(a[i]) != std::bit_cast<uint64_t>(b[i])) {
      return false;
    }
  }
  return true;
}

// a' * b
double Dot(const double* a, const double* b, Index size) {
  if (size >= 8) {
    using Map = Eigen::Map<const Eigen::VectorXd>;
    return Map(a, size).dot(Map(b, size));
  }
  double sum = 0.0;
  for (Index i = 0; i < size; ++i) sum += a[i] * b[i];
  return sum;
}

// Calls visit(loss, first row, size).
template <typename F>
void ForEachGroup(const std::vector<ResidualGroup>& groups, const F& visit) {
  Index row = 0;
  for (const ResidualGroup& group : groups) {
    visit(group.loss, row, group.size);
    row += group.size;
  }
}

}  // namespace

StageEvaluator::StageEvaluator(Stage* stage, Index index,
                               const Options& options)
    : stage_(stage),
      structure_(stage->structure()),
      index_(index),
      central_step_(options.differences == FiniteDifferenceScheme::kCentral
                        ? kCentralStep
                        : 0.0),
      num_x_(structure_.state->point_size()),
      num_u_(structure_.num_controls),
      num_p_(structure_.num_parameters),
      space_(structure_.state, num_u_ + num_p_) {
  const auto probed = [&](DerivativeSource source) {
    return options.replace_first ||
           source == DerivativeSource::kFiniteDifference;
  };
  const auto supply = [&](const std::optional<DerivativeSource>& source) {
    const bool probe =
        source.has_value() && (options.replace_second ||
                               *source == DerivativeSource::kFiniteDifference);
    return Supply{.analytic = source.has_value() && !probe, .probed = probe};
  };
  const auto add = [](bool probe, bool* analytic, bool* probes) {
    (probe ? *probes : *analytic) = true;
  };
  add(probed(structure_.cost_gradient), &analytic_.cost, &probed_.cost);
  cost_hessian_ = supply(structure_.cost_hessian);
  for (const ResidualGroup& group : structure_.residuals) {
    const bool probe =
        probed(group.jacobian.value_or(structure_.residual_jacobian));
    residual_probed_.insert(residual_probed_.end(), group.size, probe);
    if (group.size > 0) add(probe, &analytic_.residuals, &probed_.residuals);
    const Supply second =
        supply(group.hessian.has_value() ? group.hessian
                                         : structure_.residual_hessian);
    residual_hessian_.insert(residual_hessian_.end(), group.size, second);
    if (group.size > 0) {
      calls_residual_hessian_ |= second.analytic;
      probes_residual_hessian_ |= second.probed;
    }
  }
  for (const ConstraintGroup& group : structure_.constraints) {
    const Index size = group.lower.size();
    const bool probe =
        probed(group.jacobian.value_or(structure_.constraint_jacobian));
    constraint_probed_.insert(constraint_probed_.end(), size, probe);
    if (size > 0) add(probe, &analytic_.constraints, &probed_.constraints);
    std::optional<DerivativeSource> hessian = structure_.constraint_hessian;
    if (hessian.has_value() && group.hessian.has_value()) {
      hessian = group.hessian;
    }
    constraint_hessian_.insert(constraint_hessian_.end(), size,
                               supply(hessian));
  }
  num_residuals_ = static_cast<Index>(residual_probed_.size());
  num_constraints_ = static_cast<Index>(constraint_probed_.size());
  Index num_next = 0;
  if (structure_.next_state != nullptr) {
    add(probed(structure_.dynamics_jacobian), &analytic_.dynamics,
        &probed_.dynamics);
    dynamics_hessian_ = supply(structure_.dynamics_hessian);
    num_gap_ = structure_.next_state->tangent_size();
    num_next = structure_.next_state->point_size();
    if (!structure_.next_state->is_euclidean()) {
      next_ = structure_.next_state.get();
    }
  }
  probes_hessian_ = cost_hessian_.probed || dynamics_hessian_.probed;
  calls_hessian_ = cost_hessian_.analytic || dynamics_hessian_.analytic;
  for (const Supply& s : constraint_hessian_) {
    probes_hessian_ |= s.probed;
    calls_hessian_ |= s.analytic;
  }

  const Index n = space_.num_steps();
  point_ = Eigen::VectorXd::Zero(space_.num_points());
  at_.emplace(StagePoint{index_, point_.head(num_x_),
                         point_.segment(num_x_, num_u_), point_.tail(num_p_)});
  prediction_ = Eigen::VectorXd::Zero(num_next);
  dx_ = Eigen::VectorXd::Zero(n);
  first_ = MakeWorkspace();
  if (next_ != nullptr) {
    raw_dynamics_ = Eigen::MatrixXd::Zero(num_gap_, n);
    gap_to_ = Eigen::MatrixXd::Zero(num_gap_, num_gap_);
    gap_from_ = gap_to_;
  }
  tangent_ = Eigen::VectorXd::Zero(num_gap_);
  weighted_jacobian_ = Eigen::MatrixXd::Zero(num_residuals_, n);
  product_ = Eigen::VectorXd::Zero(n);
  row_nonzeros_ = Eigen::Matrix<Index, Eigen::Dynamic, 1>::Zero(num_residuals_);
  columns_of_row_ = Eigen::VectorXi::Zero(n);
  dynamics_weights_ = tangent_;
  constraint_weights_ = Eigen::VectorXd::Zero(num_constraints_);
  if (supplies_residual_hessian()) {
    loss_weights_ = Eigen::VectorXd::Zero(num_residuals_);
    residual_weights_ = loss_weights_;
  }
  if (calls_residual_hessian_) {
    residual_curvature_ = Eigen::MatrixXd::Zero(n, n);
  }
  hessian_point_ = point_;
  if (!probes_hessian_ && !probes_residual_hessian_) return;
  second_ = MakeWorkspace();
  second_residuals_ = weighted_jacobian_;
  second_dynamics_ = Eigen::MatrixXd::Zero(num_gap_, n);
  second_constraints_ = Eigen::MatrixXd::Zero(num_constraints_, n);
  hessian_probe_ = point_;
  hessian_steps_ = first_.steps;
  base_product_ = product_;
  columns_ = Eigen::MatrixXd::Zero(n, n);
}

StageEvaluator::Workspace StageEvaluator::MakeWorkspace() const {
  Workspace work;
  work.gradient = Eigen::VectorXd::Zero(space_.num_steps());
  work.base.residuals = Eigen::VectorXd::Zero(num_residuals_);
  work.base.next = prediction_;
  work.base.constraints = Eigen::VectorXd::Zero(num_constraints_);
  work.forward = work.base;
  work.backward = work.base;
  work.point = point_;
  work.probe = point_;
  work.steps = {work.gradient, work.gradient};
  return work;
}

bool StageEvaluator::supplies_hessian() const {
  return structure_.cost_hessian.has_value() ||
         (num_gap_ > 0 && structure_.dynamics_hessian.has_value()) ||
         (num_constraints_ > 0 && structure_.constraint_hessian.has_value());
}

void StageEvaluator::Restart(const Bounds& parameters) {
  ForgetPoint();
  num_probes_ = 0;
  const Eigen::VectorXd p_lower = parameters.lower.Expand(num_p_);
  const Eigen::VectorXd p_upper = parameters.upper.Expand(num_p_);
  const auto bound = [&](Index i, const Eigen::VectorXd& x,
                         const Eigen::VectorXd& u, const Eigen::VectorXd& p,
                         double none) {
    if (i < num_x_) return x.size() > 0 ? x[i] : none;
    if (i < num_x_ + num_u_) return u.size() > 0 ? u[i - num_x_] : none;
    return p[i - num_x_ - num_u_];
  };
  for (Index j = 0; j < space_.num_steps(); ++j) {
    const Index i = space_.point_of_step()[j];
    if (i < 0) continue;
    space_.lower[j] =
        bound(i, structure_.x_lower, structure_.u_lower, p_lower, -kInfinity);
    space_.upper[j] =
        bound(i, structure_.x_upper, structure_.u_upper, p_upper, kInfinity);
  }
  // Every solve starts with matrices at zero.
  raw_dynamics_.setZero();
  residual_curvature_.setZero();
  second_residuals_.setZero();
  second_dynamics_.setZero();
  second_constraints_.setZero();
}

void StageEvaluator::MoveTo(const double* xu, const double* parameters) {
  const Index nxu = num_x_ + num_u_;
  double* point = point_.data();
  if (has_point_ && SameBits(point, xu, nxu) &&
      SameBits(point + nxu, parameters, num_p_)) {
    return;
  }
  for (Index i = 0; i < nxu; ++i) point[i] = xu[i];
  for (Index i = 0; i < num_p_; ++i) point[nxu + i] = parameters[i];
  has_point_ = true;
  has_prediction_ = false;
  stage_->NewPoint(At());
}

void StageEvaluator::StepAccepted(const ConstVectorRef& xu,
                                  const ConstVectorRef& parameters) {
  stage_->StepAccepted(
      {index_, xu.head(num_x_), xu.segment(num_x_, num_u_), parameters});
}

const Eigen::VectorXd& StageEvaluator::NextState() {
  if (!has_prediction_) {
    stage_->Dynamics(At(), prediction_, nullptr);
    has_prediction_ = true;
  }
  return prediction_;
}

void StageEvaluator::GapFrom(const ConstVectorRef& next,
                             const ConstVectorRef& predicted,
                             VectorRef gap) const {
  if (next_ == nullptr) {
    gap = predicted - next;
  } else {
    next_->Difference(next, predicted, gap);
  }
}

double StageEvaluator::TotalLoss(const ConstVectorRef& residuals) const {
  double total = 0.0;
  ForEachGroup(structure_.residuals,
               [&](const Loss& loss, Index row, Index size) {
                 const double s = residuals.segment(row, size).squaredNorm();
                 total += 0.5 * Weight(loss) * EvaluateLoss(loss, s).value;
               });
  return total;
}

void StageEvaluator::Probe(const StageParts& parts, const Eigen::VectorXd& z,
                           Sample& sample) {
  ++num_probes_;
  MoveToPoint(z);
  if (parts.cost) sample.cost = Cost();
  if (parts.residuals) Residuals(sample.residuals);
  if (parts.dynamics) stage_->Dynamics(At(), sample.next, nullptr);
  if (parts.constraints) Constraints(sample.constraints);
}

void StageEvaluator::Raw(const StageParts& parts, MatrixRef residuals,
                         MatrixRef dynamics, MatrixRef constraints,
                         Workspace& work) {
  if (parts.cost) {
    work.gradient.setZero();
    VectorRef gradient = work.gradient;
    work.base.cost = stage_->Cost(At(), analytic_.cost ? &gradient : nullptr);
  }
  if (parts.residuals) {
    stage_->Residuals(At(), work.base.residuals,
                      analytic_.residuals ? &residuals : nullptr);
  }
  if (parts.dynamics) {
    if (analytic_.dynamics) {
      stage_->Dynamics(At(), work.base.next, &dynamics);
      for (Index i = 0; i < prediction_.size(); ++i) {
        prediction_[i] = work.base.next[i];
      }
      has_prediction_ = true;
    } else {
      work.base.next = NextState();
    }
  }
  if (parts.constraints) {
    stage_->Constraints(At(), work.base.constraints,
                        analytic_.constraints ? &constraints : nullptr);
  }
  const StageParts probe = parts & probed_;
  if (!probe.any()) return;

  work.point = point_;
  work.probe = point_;
  space_.ChooseSteps(work.point, central_step_, kOneSidedStep, &work.steps);
  // Fills in column j, and returns whether it is defined.
  const auto difference = [&](Index j) {
    const Sample* a = &work.base;
    const Sample* b = &work.base;
    const absl::Span<const Index> column(&j, 1);
    if (work.steps.plus[j] > 0.0) {
      space_.Move(work.point, column, 1.0, work.steps.plus, dx_, work.probe);
      Probe(probe, work.probe, work.forward);
      a = &work.forward;
    }
    if (work.steps.minus[j] > 0.0) {
      space_.Move(work.point, column, -1.0, work.steps.minus, dx_, work.probe);
      Probe(probe, work.probe, work.backward);
      b = &work.backward;
    }
    space_.Restore(work.point, column, work.probe);
    const double step = work.steps.plus[j] + work.steps.minus[j];
    // Without room to move, a and b are the same and everything below is 0.
    const double scale = step > 0.0 ? 1.0 / step : 0.0;
    bool defined = true;
    if (probe.cost) {
      work.gradient[j] = scale * (a->cost - b->cost);
      defined &= std::isfinite(work.gradient[j]);
    }
    if (probe.residuals) {
      auto out = residuals.dense().col(j);
      for (Index i = 0; i < num_residuals_; ++i) {
        if (!residual_probed_[i]) continue;
        out[i] = scale * (a->residuals[i] - b->residuals[i]);
        defined &= std::isfinite(out[i]);
      }
    }
    if (probe.dynamics) {
      auto out = dynamics.dense().col(j);
      if (next_ == nullptr) {
        out = scale * (a->next - b->next);
      } else {
        next_->Difference(work.base.next, a->next, tangent_);
        out = scale * tangent_;
        next_->Difference(work.base.next, b->next, tangent_);
        out -= scale * tangent_;
      }
      defined &= out.allFinite();
    }
    if (probe.constraints) {
      auto out = constraints.dense().col(j);
      for (Index i = 0; i < num_constraints_; ++i) {
        if (!constraint_probed_[i]) continue;
        out[i] = scale * (a->constraints[i] - b->constraints[i]);
        defined &= std::isfinite(out[i]);
      }
    }
    return defined;
  };
  const auto is_defined_here = [&] {
    return (!probe.cost || std::isfinite(work.base.cost)) &&
           (!probe.residuals || work.base.residuals.allFinite()) &&
           (!probe.dynamics || work.base.next.allFinite()) &&
           (!probe.constraints || work.base.constraints.allFinite());
  };
  for (Index j = 0; j < num_steps(); ++j) {
    if (difference(j) || !is_defined_here()) continue;
    space_.TryEachSide(work.point, j, kOneSidedStep, &work.steps,
                       [&] { return difference(j); });
  }
}

void StageEvaluator::Differentiate(const StageParts& parts,
                                   const ConstVectorRef& next,
                                   MatrixRef residuals, MatrixRef gap,
                                   MatrixRef gap_next, MatrixRef constraints) {
  for (Index i = 0; i < point_.size(); ++i) hessian_point_[i] = point_[i];
  if (next_ == nullptr) {
    Raw(parts, residuals, gap, constraints, first_);
    if (parts.dynamics && gap_next.rows() > 0) {
      gap_next.dense().setZero();
      gap_next.dense().diagonal().setConstant(-1.0);
    }
    return;
  }
  Raw(parts, residuals, raw_dynamics_, constraints, first_);
  if (parts.dynamics) {
    next_->DifferenceJacobians(next, first_.base.next, gap_next, gap_to_);
    gap.dense().noalias() = gap_to_.lazyProduct(raw_dynamics_);
  }
}

void StageEvaluator::PrepareHessian(const ConstVectorRef& next) {
  hessian_point_ = point_;
  if (next_ != nullptr && dynamics_hessian_.any()) {
    next_->DifferenceJacobians(next, NextState(), gap_from_, gap_to_);
  }
}

void StageEvaluator::AddLossGradient(MatrixRef jacobian_ref, VectorRef gradient,
                                     VectorRef diagonal) {
  const auto jacobian = jacobian_ref.dense();
  if (structure_.residuals.empty()) diagonal.setZero();
  ForEachGroup(
      structure_.residuals, [&](const Loss& loss, Index row, Index size) {
        const auto r = residuals().segment(row, size);
        const auto rows = jacobian.middleRows(row, size);
        const bool is_first = &loss == &structure_.residuals.front().loss;
        double first, along, across = 0.0;
        if (const auto* plain = std::get_if<LeastSquares>(&loss)) {
          first = along = plain->weight;
        } else {
          const double s = r.squaredNorm();
          const GaussNewtonWeight weight = EvaluateGaussNewtonWeight(loss, s);
          first = Weight(loss) * EvaluateLoss(loss, s).first;
          along = weight.first;
          across = weight.second;
        }
        for (Index j = 0; j < num_steps(); ++j) {
          const double* column = rows.data() + j * rows.outerStride();
          const double product = Dot(column, r.data(), size);
          gradient[j] += first * product;
          const double term =
              along * Dot(column, column, size) + across * product * product;
          diagonal[j] = is_first ? term : diagonal[j] + term;
        }
      });
}

// Most residuals of a large stage track one variable each.
bool StageEvaluator::AddSparseGaussNewton(const MatrixRef::DenseMap& jacobian,
                                          MatrixRef::DenseMap hessian) {
  const Index n = num_steps();
  const Index num_rows = num_residuals_;
  // An entry costs several times what it does in a dense product.
  const Index limit = n * n * num_rows;
  const auto add_row = [&](Index r, const int* columns, Index count) {
    for (Index b = 0; b < count; ++b) {
      const Index j = columns[b];
      const double right = weighted_jacobian_(r, j);
      for (Index a = b; a < count; ++a) {
        const Index i = columns[a];
        hessian(i, j) += jacobian(r, i) * right;
      }
    }
  };
  Index* nonzeros = row_nonzeros_.data();
  for (Index r = 0; r < num_rows; ++r) nonzeros[r] = 0;
  for (Index j = 0; j < n; ++j) {
    const double* column = jacobian.data() + j * jacobian.outerStride();
    for (Index r = 0; r < num_rows; ++r) nonzeros[r] += column[r] != 0.0;
  }
  Index squares = 0;
  for (Index r = 0; r < num_rows; ++r) squares += nonzeros[r] * nonzeros[r];
  if (12 * squares > limit) return false;
  for (Index r = 0; r < num_rows; ++r) {
    int count = 0;
    for (Index j = 0; count < nonzeros[r]; ++j) {
      if (jacobian(r, j) != 0.0) columns_of_row_[count++] = static_cast<int>(j);
    }
    add_row(r, columns_of_row_.data(), count);
  }
  return true;
}

bool StageEvaluator::AddResidualCurvature(double scale, bool exact,
                                          MatrixRef jacobian,
                                          MatrixRef hessian) {
  if (num_residuals_ == 0) return false;
  exact = exact && supplies_residual_hessian();
  AddGaussNewton(scale, exact, jacobian, hessian);
  if (!exact) return false;
  bool any = false;
  ForEachGroup(
      structure_.residuals, [&](const Loss& loss, Index row, Index size) {
        double factor = scale * Weight(loss);
        if (!std::holds_alternative<LeastSquares>(loss)) {
          const double s = residuals().segment(row, size).squaredNorm();
          any |= size > 0 && residual_hessian_[row].any() &&
                 LeavesOutSecond(loss, s);
          factor *= EvaluateLoss(loss, s).first;
        }
        const double* values = residuals().data();
        double* weights = loss_weights_.data();
        for (Index i = row; i < row + size; ++i) {
          weights[i] = factor * values[i];
        }
      });
  return AddResidualHessian(loss_weights_.data(), hessian) || any;
}

bool StageEvaluator::AddResidualHessian(const double* weights,
                                        MatrixRef hessian) {
  const auto choose_weights = [&](bool Supply::* source) {
    bool any = false;
    const Supply* supply = residual_hessian_.data();
    double* chosen = residual_weights_.data();
    for (Index i = 0, size = num_residuals_; i < size; ++i) {
      const double weight = supply[i].*source ? weights[i] : 0.0;
      chosen[i] = weight;
      any |= weight != 0.0;
    }
    return any;
  };
  bool any_curvature = false;
  if (calls_residual_hessian_ && choose_weights(&Supply::analytic)) {
    MoveToPoint(hessian_point_);
    const Index n = num_steps();
    double* curvature = residual_curvature_.data();  // Zero here.
    stage_->ResidualHessian(At(), residual_weights_, residual_curvature_);
    // Residuals are often linear.
    for (Index i = 0; i < n * n; ++i) any_curvature |= curvature[i] != 0.0;
    if (any_curvature) {
      auto out = hessian.dense();
      for (Index j = 0; j < n; ++j) {
        double* to = out.data() + j * out.outerStride();
        const double* from = curvature + j * n;
        for (Index i = j; i < n; ++i) to[i] += from[i];
      }
      for (Index i = 0; i < n * n; ++i) curvature[i] = 0.0;
    }
  }
  if (probes_residual_hessian_ && choose_weights(&Supply::probed)) {
    AddProbedHessian({.residuals = true}, 0.0, hessian);
    any_curvature = true;
  }
  return any_curvature;
}

void StageEvaluator::AddGaussNewton(double scale, bool exact,
                                    MatrixRef jacobian_ref,
                                    MatrixRef hessian_ref) {
  const Index n = num_steps();
  const Index num_rows = num_residuals_;
  const auto jacobian = jacobian_ref.dense();
  auto hessian = hessian_ref.dense();
  double* const weighted = weighted_jacobian_.data();
  ForEachGroup(
      structure_.residuals, [&](const Loss& loss, Index row, Index size) {
        const auto r = residuals().segment(row, size);
        GaussNewtonWeight weight{Weight(loss), 0.0};
        if (!std::holds_alternative<LeastSquares>(loss)) {
          weight = EvaluateGaussNewtonWeight(
              loss, r.squaredNorm(),
              exact && size > 0 && residual_hessian_[row].any());
        }
        const double factor = scale * weight.first;
        for (Index j = 0; j < n; ++j) {
          const double* from = jacobian.data() + j * jacobian.outerStride();
          double* to = weighted + j * num_rows;
          for (Index i = row; i < row + size; ++i) to[i] = factor * from[i];
        }
        if (weight.second == 0.0) return;
        product_.noalias() =
            jacobian.middleRows(row, size).transpose().lazyProduct(r);
        for (Index j = 0; j < n; ++j) {
          hessian.col(j).tail(n - j) +=
              scale * weight.second * product_[j] * product_.tail(n - j);
        }
      });
  // Eigen's product for large matrices packs its operands first, which takes
  // longer than the product for most stages.
  constexpr Index kSmall = 32;
  if (AddSparseGaussNewton(jacobian, hessian)) return;
  if (n > kSmall || num_rows > kSmall) {
    hessian.triangularView<Eigen::Lower>() +=
        jacobian.transpose() * weighted_jacobian_;
    return;
  }
  for (Index j = 0; j < n; ++j) {
    const double* right = weighted + j * num_rows;
    double* to = hessian.data() + j * hessian.outerStride();
    for (Index i = j; i < n; ++i) {
      const double* left = jacobian.data() + i * jacobian.outerStride();
      double sum = 0.0;
      for (Index r = 0; r < num_rows; ++r) sum += left[r] * right[r];
      to[i] += sum;
    }
  }
}

void StageEvaluator::LagrangianHessian(double cost_scale,
                                       const double* gap_weights,
                                       const double* constraint_weights,
                                       MatrixRef hessian) {
  const Index n = num_steps();
  if (auto out = hessian.dense(); out.outerStride() == n) {
    Eigen::Map<Eigen::VectorXd>(out.data(), n * n).setZero();
  } else {
    out.setZero();
  }
  const bool wants_dynamics = gap_weights != nullptr && dynamics_hessian_.any();
  if (wants_dynamics) {
    if (next_ == nullptr) {
      for (Index i = 0; i < num_gap_; ++i)
        dynamics_weights_[i] = gap_weights[i];
    } else {
      dynamics_weights_.noalias() = gap_to_.transpose().lazyProduct(
          Eigen::Map<const Eigen::VectorXd>(gap_weights, num_gap_));
    }
  }
  const auto choose_weights = [&](bool Supply::* source) {
    bool any = false;
    if (constraint_weights == nullptr) return any;
    for (Index i = 0; i < num_constraints_; ++i) {
      const bool used = constraint_hessian_[i].*source;
      any |= used;
      constraint_weights_[i] = used ? constraint_weights[i] : 0.0;
    }
    return any;
  };
  const bool analytic_constraints = choose_weights(&Supply::analytic);
  const bool analytic_dynamics = wants_dynamics && dynamics_hessian_.analytic;
  const double analytic_cost = cost_hessian_.analytic ? cost_scale : 0.0;
  if (analytic_cost != 0.0 || analytic_dynamics || analytic_constraints) {
    MoveToPoint(hessian_point_);
    const Index num_dynamics = analytic_dynamics ? num_gap_ : 0;
    const Index num_constraints = analytic_constraints ? num_constraints_ : 0;
    if (!multipliers_.has_value() ||
        multipliers_->dynamics.size() != num_dynamics ||
        multipliers_->constraints.size() != num_constraints) {
      multipliers_.emplace(
          StageMultipliers{0.0, dynamics_weights_.head(num_dynamics),
                           constraint_weights_.head(num_constraints)});
    }
    multipliers_->cost_scale = analytic_cost;
    stage_->LagrangianHessian(At(), *multipliers_, hessian);
  }
  if (!probes_hessian_) return;
  const bool probed_constraints = choose_weights(&Supply::probed);
  AddProbedHessian({.cost = cost_hessian_.probed && cost_scale != 0.0,
                    .dynamics = wants_dynamics && dynamics_hessian_.probed,
                    .constraints = probed_constraints},
                   cost_scale, hessian);
}

void StageEvaluator::AddProbedHessian(const StageParts& parts,
                                      double cost_scale, MatrixRef hessian) {
  if (!parts.any()) return;
  // The gradient of the weighted sum at `z`.
  const auto evaluate = [&](const Eigen::VectorXd& z, Eigen::VectorXd& result) {
    ++num_probes_;
    MoveToPoint(z);
    Raw(parts, second_residuals_, second_dynamics_, second_constraints_,
        second_);
    result.setZero();
    if (parts.cost) result = cost_scale * second_.gradient;
    if (parts.residuals) {
      result.noalias() +=
          second_residuals_.transpose().lazyProduct(residual_weights_);
    }
    if (parts.dynamics) {
      result.noalias() +=
          second_dynamics_.transpose().lazyProduct(dynamics_weights_);
    }
    if (parts.constraints) {
      result.noalias() +=
          second_constraints_.transpose().lazyProduct(constraint_weights_);
    }
  };
  evaluate(hessian_point_, base_product_);
  const double size = (parts & probed_).any() ? kNestedStep : kOneSidedStep;
  space_.ChooseSteps(hessian_point_, 0.0, size, &hessian_steps_);
  hessian_probe_ = hessian_point_;
  // Fills in column j, and returns whether it is defined.
  const auto difference = [&](Index j) {
    auto out = columns_.col(j);
    const bool forward = hessian_steps_.plus[j] > 0.0;
    const Eigen::VectorXd& steps =
        forward ? hessian_steps_.plus : hessian_steps_.minus;
    if (steps[j] == 0.0) {
      out.setZero();
      return true;
    }
    const absl::Span<const Index> column(&j, 1);
    const double sign = forward ? 1.0 : -1.0;
    space_.Move(hessian_point_, column, sign, steps, dx_, hessian_probe_);
    evaluate(hessian_probe_, product_);
    space_.Restore(hessian_point_, column, hessian_probe_);
    out = (product_ - base_product_) / (sign * steps[j]);
    return out.allFinite();
  };
  for (Index j = 0; j < num_steps(); ++j) {
    if (difference(j)) continue;
    space_.TryEachSide(hessian_point_, j, size, &hessian_steps_,
                       [&] { return difference(j); });
  }
  // On a manifold, derivatives of the gradient along steps are not symmetric,
  // even if exact. Their mean is the second derivative with respect to a step.
  auto out = hessian.dense();
  for (Index j = 0; j < num_steps(); ++j) {
    for (Index i = j; i < num_steps(); ++i) {
      out(i, j) += 0.5 * (columns_(i, j) + columns_(j, i));
    }
  }
}

}  // namespace slop
