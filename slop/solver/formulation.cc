#include "slop/solver/formulation.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <variant>

namespace slop {
namespace {

RowTreatment FromHandling(const Handling& handling) {
  RowTreatment result;
  if (IsAugmentedLagrangian(handling))
    result.method = RowMethod::kAugmentedLagrangian;
  return result;
}

// Whether r is the plain violation of the row's bounds: the slack is the
// projection of c, and there are no elastics.
bool IsProjected(const RowTreatment& row) {
  return !row.barrier && !row.elastic &&
         (row.method == RowMethod::kExact ||
          row.method == RowMethod::kPenalized);
}

}  // namespace

std::vector<RowTreatment> AssignTreatments(const ProblemInfo& info,
                                           const SolverConfig& config) {
  std::vector<RowTreatment> result;
  AssignTreatments(info, config, &result);
  return result;
}

void AssignTreatments(const ProblemInfo& info, const SolverConfig& config,
                      std::vector<RowTreatment>* treatments) {
  const bool barrier = std::holds_alternative<Barrier>(config.inequalities);
  const bool exact = std::holds_alternative<Exact>(config.inequalities);
  treatments->assign(info.num_rows, RowTreatment());
  for (Index i = 0; i < info.num_rows; ++i) {
    RowTreatment& row = (*treatments)[i];
    if (info.row_type[i] == RowType::kFree) {
      row.method = RowMethod::kFree;
      continue;
    }
    const bool inequality = info.row_type[i] == RowType::kInequality;
    if (info.role(i) == RowRole::kInitialState) {
      row.method = RowMethod::kExact;
    } else if (info.role(i) == RowRole::kDynamics) {
      row = FromHandling(config.dynamics);
    } else if (!inequality || barrier) {
      row = FromHandling(config.equalities);
    } else {
      row = FromHandling(config.inequalities);
    }
    row.barrier = inequality && barrier;

    const std::optional<Penalty>& soft = info.soft(i);
    if (!soft.has_value()) continue;
    if (const auto* l2 = std::get_if<L2Penalty>(&*soft)) {
      // The penalty is on the unscaled violation, in units of the unscaled
      // objective.
      row = {.method = RowMethod::kAugmentedLagrangian,
             .fixed_penalty = l2->weight * info.objective_scale /
                              (info.row_scale[i] * info.row_scale[i])};
      continue;
    }
    const double weight = std::get<L1Penalty>(*soft).weight *
                          info.objective_scale / info.row_scale[i];
    if (barrier) {
      row.elastic = true;
      row.weight = weight;
    } else if (exact) {
      row.method = RowMethod::kPenalized;
      row.weight = weight;
    } else {
      row.method = RowMethod::kAugmentedLagrangian;
      row.multiplier_limit = weight;
    }
  }
}

Formulation::Formulation(
    const ProblemInfo* info, std::vector<RowTreatment> treatments,
    std::vector<std::unique_ptr<ConstraintHandler>> handlers)
    : info_(info),
      treatments_(std::move(treatments)),
      handlers_(std::move(handlers)),
      work_(Eigen::VectorXd::Zero(info->num_steps)) {
  eigen_assert(static_cast<Index>(treatments_.size()) == info->num_rows);
  if (std::find(info->fixed.begin(), info->fixed.end(), 1) !=
      info->fixed.end()) {
    pinned_ = info->fixed;
  }
}

void Formulation::ScalingChanged(const SolverConfig& config) {
  AssignTreatments(*info_, config, &treatments_);
  for (const auto& handler : handlers_) handler->SetWeights(treatments_);
}

void Formulation::PreparePoint(const Trajectory* warm, Iterate* iterate) {
  for (Index j = 0; j < info_->num_steps; ++j) {
    if (info_->fixed[j]) iterate->x[info_->point_of_step[j]] = info_->lower[j];
  }
  // Exact methods keep x inside its bounds, so they have to start there.
  if (handlers_.empty()) {
    for (Index j = 0; j < info_->num_steps; ++j) {
      const Index p = info_->point_of_step[j];
      if (p < 0) continue;
      iterate->x[p] =
          std::clamp(iterate->x[p], info_->lower[j], info_->upper[j]);
    }
  }
  for (const auto& handler : handlers_) handler->PreparePoint(warm, iterate);
}

void Formulation::Initialize(const Trajectory* warm, const Values& values,
                             Iterate* iterate) {
  for (Index i = 0; i < info_->num_rows; ++i) {
    if (info_->row_type[i] == RowType::kEquality) {
      iterate->slack[i] = info_->row_lower[i];
    }
    if (treatments_[i].method == RowMethod::kFree) iterate->lambda[i] = 0.0;
  }
  for (const auto& handler : handlers_) {
    handler->Initialize(warm, values, iterate);
  }
  UpdateSlacks(values, iterate);
}

void Formulation::ChooseParameters(const Trajectory* warm, const Values& values,
                                   const Derivatives& derivatives,
                                   Iterate* iterate) {
  for (const auto& handler : handlers_) {
    handler->ChooseParameters(warm, derivatives);
  }
  UpdateSlacks(values, iterate);  // Some depend on the parameters.
}

void Formulation::UpdateSlacks(const Values& values, Iterate* iterate) const {
  for (Index i = 0; i < info_->num_rows; ++i) {
    if (treatments_[i].method == RowMethod::kFree) {
      iterate->slack[i] = values.rows[i];
    } else if (info_->row_type[i] == RowType::kInequality &&
               IsProjected(treatments_[i])) {
      iterate->slack[i] =
          std::clamp(values.rows[i], info_->row_lower[i], info_->row_upper[i]);
    }
  }
  for (const auto& handler : handlers_) handler->UpdateSlacks(values, iterate);
}

Measures Formulation::Measure(const Iterate& iterate,
                              const Values& values) const {
  Measures measures;
  measures.objective = objective_weight() * values.objective;
  for (Index i = 0; i < info_->num_rows; ++i) {
    const RowTreatment& row = treatments_[i];
    if (row.method == RowMethod::kExact) {
      measures.infeasibility += std::abs(iterate.Residual(values, i));
    } else if (row.method == RowMethod::kPenalized) {
      measures.objective += row.weight * std::abs(iterate.Residual(values, i));
    }
  }
  for (const auto& handler : handlers_) {
    handler->AddMeasures(iterate, values, &measures);
  }
  return measures;
}

double Formulation::objective_weight() const {
  double weight = 1.0;
  for (const auto& handler : handlers_) weight *= handler->objective_weight();
  return weight;
}

void Formulation::HessianWeights(const Iterate& iterate, const Values& values,
                                 VectorRef weights) const {
  weights = iterate.lambda;
  for (const auto& handler : handlers_) {
    handler->SetHessianWeights(iterate, values, weights);
  }
}

void Formulation::BuildKkt(const Iterate& iterate, const Values& values,
                           const Derivatives& derivatives, KktSystem* system,
                           VectorRef rhs) const {
  const Index n = info_->num_steps;
  if (system != nullptr) {
    system->Reset();
    system->pinned = pinned_;
  }
  auto rhs_x = rhs.head(n);
  rhs_x = -objective_weight() * derivatives.gradient;
  derivatives.jacobian.TransposeMultiplyAdd(-1.0, iterate.lambda, rhs_x);
  for (Index i = 0; i < info_->num_rows; ++i) {
    if (treatments_[i].method == RowMethod::kFree) {
      rhs[n + i] = -iterate.lambda[i];
      if (system != nullptr) system->kinds[i] = RowKind::kInactive;
    } else {
      rhs[n + i] = -iterate.Residual(values, i);
    }
  }
  for (const auto& handler : handlers_) {
    handler->AddKkt(iterate, values, system, rhs);
  }
  for (Index j = 0; j < n; ++j) {
    if (info_->fixed[j]) rhs_x[j] = 0.0;
  }
}

bool Formulation::PlanActiveSet(const Iterate& iterate, const Values& values,
                                const Step* step) {
  bool changed = false;
  for (const auto& handler : handlers_) {
    changed |= handler->PlanActiveSet(iterate, values, step);
  }
  return changed;
}

void Formulation::CompleteStep(const Iterate& iterate, const Values& values,
                               const Derivatives& derivatives,
                               const HessianView& hessian, Step* step,
                               const KktProducts* products) const {
  step->slack.setZero();
  step->above.setZero();
  step->below.setZero();
  step->slack_z_lower.setZero();
  step->slack_z_upper.setZero();
  step->above_z.setZero();
  step->below_z.setZero();
  step->z_lower.setZero();
  step->z_upper.setZero();
  step->max_primal = 1.0;
  step->max_dual = 1.0;
  step->model = StepModel();

  if (products != nullptr) {
    step->jacobian_dx = products->jacobian_dx;
  } else {
    step->jacobian_dx.setZero();
    derivatives.jacobian.MultiplyAdd(1.0, step->dx, step->jacobian_dx);
  }
  StepModel& model = step->model;
  model.linear = objective_weight() * derivatives.gradient.dot(step->dx);
  model.quadratic = hessian.identity * step->dx.squaredNorm();
  if (products != nullptr) {
    model.quadratic += products->hessian_dx.dot(step->dx);
  } else if (hessian.matrix != nullptr) {
    work_.setZero();
    hessian.matrix->MultiplyAdd(1.0, step->dx, work_);
    model.quadratic += work_.dot(step->dx);
  }
  if (const LowRankUpdate* low_rank = hessian.low_rank; low_rank != nullptr) {
    for (Index c = 0; c < low_rank->sigma.size(); ++c) {
      const double product = low_rank->u.col(c).dot(step->dx);
      model.quadratic += low_rank->sigma[c] * product * product;
    }
  }
  for (const auto& handler : handlers_) {
    handler->CompleteStep(iterate, values, step);
  }
  for (Index i = 0; i < info_->num_rows; ++i) {
    const RowTreatment& row = treatments_[i];
    if (row.method != RowMethod::kExact &&
        row.method != RowMethod::kPenalized) {
      continue;
    }
    double after;
    if (IsProjected(row)) {
      const double c = values.rows[i] + step->jacobian_dx[i];
      after = c - std::clamp(c, info_->row_lower[i], info_->row_upper[i]);
    } else {
      after = iterate.Residual(values, i) + step->jacobian_dx[i] -
              step->slack[i] - step->above[i] + step->below[i];
    }
    if (row.method == RowMethod::kExact) {
      model.infeasibility += std::abs(after);
    } else {
      // The full step's change of a convex function bounds its derivative.
      model.linear += row.weight *
                      (std::abs(after) - std::abs(iterate.Residual(values, i)));
    }
  }
}

void Formulation::StepAccepted(const Values& values, Iterate* iterate) {
  for (const auto& handler : handlers_) handler->StepAccepted(values, iterate);
}

void Formulation::LagrangianGradient(const Iterate& iterate,
                                     const Derivatives& derivatives,
                                     VectorRef gradient) const {
  gradient = objective_weight() * derivatives.gradient + iterate.z_upper -
             iterate.z_lower;
  derivatives.jacobian.TransposeMultiplyAdd(1.0, iterate.lambda, gradient);
}

bool Formulation::Update(const ConstVectorRef& gradient, const Values& values,
                         Iterate* iterate) {
  bool changed = false;
  for (const auto& handler : handlers_) {
    changed |= handler->Update(gradient, values, iterate);
  }
  return changed;
}

void Formulation::SaveParameters(Trajectory* trajectory) const {
  for (const auto& handler : handlers_) handler->SaveParameters(trajectory);
}

double Formulation::LargestPenalty() const {
  double largest = 0.0;
  for (const auto& handler : handlers_) {
    largest = std::max(largest, handler->LargestPenalty());
  }
  return largest;
}

}  // namespace slop
