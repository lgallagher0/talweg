#include "slop/problem/stage_builder.h"

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "slop/problem/coordinates.h"
#include "slop/problem/interval.h"

namespace slop {
namespace {

using Term = std::shared_ptr<const StageTerm>;

// A function whose derivatives the library approximates.
class DifferencedTerm final : public StageTerm {
 public:
  DifferencedTerm(Index size, StageBuilder::Function function)
      : size_(size), function_(std::move(function)) {}
  Index size() const override { return size_; }
  bool has_jacobian() const override { return false; }
  void Evaluate(const StagePoint& at, const SharedValues&, VectorRef values,
                MatrixRef*) const override {
    function_(at, values);
  }

 private:
  Index size_;
  StageBuilder::Function function_;
};

Term Differenced(Index size, StageBuilder::Function function) {
  if (function == nullptr) return nullptr;
  return std::make_shared<DifferencedTerm>(size, std::move(function));
}

// A stage made of terms.
class TermStage final : public Stage {
 public:
  struct Terms {
    Term dynamics;  // Null if there are none, like the others if in error.
    std::vector<Term> residuals;
    std::vector<Term> costs;
    std::vector<Term> constraints;
  };

  TermStage(StageStructure structure, Terms terms, const SharedValues& shared,
            absl::Status status)
      : structure_(std::move(structure)),
        terms_(std::move(terms)),
        status_(std::move(status)) {
    CopyShared(shared);
    if (!status_.ok()) return;
    Index max_rows = 1;
    for (const std::vector<Term>* list :
         {&terms_.residuals, &terms_.constraints}) {
      for (const Term& term : *list) {
        max_rows = std::max(max_rows, term->size());
      }
    }
    if (terms_.dynamics != nullptr) {
      max_rows = std::max(max_rows, terms_.dynamics->size());
    }
    const Index rest = structure_.num_controls + structure_.num_parameters;
    const Index n = structure_.state->tangent_size() + rest;
    map_ = CoordinateMap({structure_.state, Euclidean(rest)}, max_rows);
    values_ = Eigen::VectorXd::Zero(max_rows);
    cost_gradients_.assign(terms_.costs.size(), Eigen::MatrixXd::Zero(1, n));
    if (terms_.dynamics != nullptr && !structure_.next_state->is_euclidean() &&
        terms_.dynamics->uses_coordinates()) {
      const Index points = structure_.next_state->point_size();
      const Index steps = structure_.next_state->tangent_size();
      next_step_ = Eigen::MatrixXd::Zero(steps, points);
      next_jacobian_ = Eigen::MatrixXd::Zero(points, n);
      next_weights_ = Eigen::VectorXd::Zero(points);
    }
  }

  TermStage(const TermStage& other)
      : structure_(other.structure_),
        terms_(other.terms_),
        status_(other.status_),
        map_(other.map_),
        values_(other.values_),
        cost_gradients_(other.cost_gradients_),
        next_step_(other.next_step_),
        next_jacobian_(other.next_jacobian_),
        next_weights_(other.next_weights_) {
    CopyShared(other.shared_);
  }

  const StageStructure& structure() const override { return structure_; }
  absl::Status Validate() const override { return status_; }
  std::unique_ptr<Stage> Clone() const override {
    return std::make_unique<TermStage>(*this);
  }

  void NewPoint(const StagePoint& at) override {
    for (const auto& slot : shared_.slots) slot->Compute(at);
    map_is_current_ = false;
  }

  double Cost(const StagePoint& at, VectorRef* gradient) override {
    double sum = 0.0;
    if (gradient != nullptr) gradient->setZero();
    for (size_t t = 0; t < terms_.costs.size(); ++t) {
      double value = 0.0;
      Eigen::Map<Eigen::VectorXd> values(&value, 1);
      if (gradient == nullptr) {
        Evaluate(*terms_.costs[t], at, values, nullptr);
      } else {
        MatrixRef row = cost_gradients_[t];
        Evaluate(*terms_.costs[t], at, values, &row);
        *gradient += cost_gradients_[t].row(0).transpose();
      }
      sum += value;
    }
    return sum;
  }

  void Residuals(const StagePoint& at, VectorRef values,
                 MatrixRef* jacobian) override {
    EvaluateAll(terms_.residuals, at, values, jacobian);
  }
  void Constraints(const StagePoint& at, VectorRef values,
                   MatrixRef* jacobian) override {
    EvaluateAll(terms_.constraints, at, values, jacobian);
  }

  void Dynamics(const StagePoint& at, VectorRef next_state,
                MatrixRef* jacobian) override {
    const StageTerm& term = *terms_.dynamics;
    if (jacobian == nullptr || next_jacobian_.size() == 0) {
      Evaluate(term, at, next_state, jacobian);
      return;
    }
    MatrixRef by_coordinate = next_jacobian_;
    Evaluate(term, at, next_state, &by_coordinate);
    structure_.next_state->DifferenceJacobian(next_state, next_step_);
    jacobian->dense().noalias() = next_step_.lazyProduct(next_jacobian_);
  }

  void LagrangianHessian(const StagePoint& at, const StageMultipliers& weights,
                         MatrixRef hessian) override {
    hessian.dense().setZero();
    if (weights.cost_scale != 0.0) {
      const Eigen::Matrix<double, 1, 1> scale(weights.cost_scale);
      for (const Term& term : terms_.costs) {
        AddHessian(*term, at, scale, hessian);
      }
    }
    if (weights.dynamics.size() > 0) {
      if (next_jacobian_.size() == 0) {
        AddHessian(*terms_.dynamics, at, weights.dynamics, hessian);
      } else {
        auto predicted = values_.head(terms_.dynamics->size());
        Evaluate(*terms_.dynamics, at, predicted, nullptr);
        structure_.next_state->DifferenceJacobian(predicted, next_step_);
        next_weights_.noalias() =
            next_step_.transpose().lazyProduct(weights.dynamics);
        AddHessian(*terms_.dynamics, at, next_weights_, hessian);
      }
    }
    Index row = 0;
    if (weights.constraints.size() == 0) return;
    for (const Term& term : terms_.constraints) {
      AddHessian(*term, at, weights.constraints.segment(row, term->size()),
                 hessian);
      row += term->size();
    }
  }

  void ResidualHessian(const StagePoint& at, const ConstVectorRef& weights,
                       MatrixRef hessian) override {
    Index row = 0;
    for (const Term& term : terms_.residuals) {
      AddHessian(*term, at, weights.segment(row, term->size()), hessian);
      row += term->size();
    }
  }

 private:
  void CopyShared(const SharedValues& shared) {
    for (const auto& slot : shared.slots) {
      shared_.slots.push_back(slot->Clone());
    }
  }

  void UpdateMap(const StagePoint& at) {
    if (map_is_current_) return;
    map_.SetPoint(0, at.x);
    if (!rest_is_set_) {
      map_.SetPoint(1, Eigen::VectorXd::Zero(structure_.num_controls +
                                             structure_.num_parameters));
      rest_is_set_ = true;
    }
    map_is_current_ = true;
  }

  void Evaluate(const StageTerm& term, const StagePoint& at, VectorRef values,
                MatrixRef* jacobian) {
    if (jacobian == nullptr || !term.has_jacobian()) {
      term.Evaluate(at, shared_, values, nullptr);
    } else if (map_.needed() && term.uses_coordinates()) {
      UpdateMap(at);
      MatrixRef by_coordinate = map_.Jacobian(term.size());
      term.Evaluate(at, shared_, values, &by_coordinate);
      map_.ConvertJacobian(term.size(), *jacobian);
    } else {
      term.Evaluate(at, shared_, values, jacobian);
    }
  }

  void EvaluateAll(const std::vector<Term>& terms, const StagePoint& at,
                   VectorRef values, MatrixRef* jacobian) {
    Index row = 0;
    for (const Term& term : terms) {
      const Index size = term->size();
      if (jacobian == nullptr) {
        Evaluate(*term, at, values.segment(row, size), nullptr);
      } else {
        MatrixRef block = jacobian->Block(row, 0, size, jacobian->cols());
        Evaluate(*term, at, values.segment(row, size), &block);
      }
      row += size;
    }
  }

  void AddHessian(const StageTerm& term, const StagePoint& at,
                  const ConstVectorRef& weights, MatrixRef hessian) {
    if (!term.has_hessian() || (weights.array() == 0.0).all()) return;
    if (!map_.needed() || !term.uses_coordinates()) {
      term.AddHessian(at, shared_, weights, hessian);
      return;
    }
    UpdateMap(at);
    MatrixRef jacobian = map_.Jacobian(term.size());
    term.Evaluate(at, shared_, values_.head(term.size()), &jacobian);
    term.AddHessian(at, shared_, weights, map_.Hessian());
    map_.AddHessian(weights, hessian);
  }

  StageStructure structure_;
  Terms terms_;
  absl::Status status_;
  SharedValues shared_;

  // For terms that use coordinates of a curved state.
  CoordinateMap map_;
  bool map_is_current_ = false;
  bool rest_is_set_ = false;
  Eigen::VectorXd values_;
  std::vector<Eigen::MatrixXd> cost_gradients_;  // One row each.
  // For dynamics that write coordinates of a curved next state.
  Eigen::MatrixXd next_step_;
  Eigen::MatrixXd next_jacobian_;
  Eigen::VectorXd next_weights_;
};

}  // namespace

StageBuilder::StageBuilder(std::shared_ptr<const Manifold> state,
                           Index num_controls, Index num_parameters)
    : state_(std::move(state)),
      num_controls_(num_controls),
      num_parameters_(num_parameters) {}

void StageBuilder::SetDynamics(Term dynamics,
                               std::shared_ptr<const Manifold> next_state) {
  has_dynamics_ = true;
  dynamics_ = Interval::Bind(std::move(dynamics), state_);
  next_state_ = next_state == nullptr ? state_ : std::move(next_state);
}

void StageBuilder::SetDynamics(Index size, Function dynamics, FiniteDifference,
                               std::shared_ptr<const Manifold> next_state) {
  SetDynamics(Differenced(size, std::move(dynamics)), std::move(next_state));
}

void StageBuilder::AddResidual(std::string name, Term residual, Loss loss) {
  residuals_.push_back({std::move(name), std::move(residual), std::move(loss)});
}

void StageBuilder::AddResidual(std::string name, Index size, Function residual,
                               FiniteDifference, Loss loss) {
  AddResidual(std::move(name), Differenced(size, std::move(residual)),
              std::move(loss));
}

void StageBuilder::AddCost(std::string name, Term cost) {
  costs_.push_back({std::move(name), std::move(cost)});
}

void StageBuilder::AddCost(std::string name, Function cost, FiniteDifference) {
  AddCost(std::move(name), Differenced(1, std::move(cost)));
}

void StageBuilder::AddConstraint(std::string name, Term constraint,
                                 Bounds bounds, std::optional<Penalty> soft) {
  constraints_.push_back(
      {std::move(name), std::move(constraint), std::move(bounds), soft});
}

void StageBuilder::AddConstraint(std::string name, Index size,
                                 Function constraint, FiniteDifference,
                                 Bounds bounds, std::optional<Penalty> soft) {
  AddConstraint(std::move(name), Differenced(size, std::move(constraint)),
                std::move(bounds), soft);
}

void StageBuilder::SetStateBounds(Bounds bounds) {
  state_bounds_ = std::move(bounds);
}

void StageBuilder::SetControlBounds(Bounds bounds) {
  control_bounds_ = std::move(bounds);
}

std::unique_ptr<Stage> StageBuilder::Build() const {
  constexpr DerivativeSource kDifference = DerivativeSource::kFiniteDifference;
  absl::Status status;
  const auto fail = [&](const auto&... message) {
    if (status.ok()) {
      status = absl::InvalidArgumentError(absl::StrCat(message...));
    }
  };
  StageStructure s;
  TermStage::Terms terms;
  s.state = state_;
  if (state_ == nullptr) {
    fail("The state's manifold is null; use Euclidean(n) for a plain vector");
    s.state = Euclidean(0);
  }
  if (num_controls_ < 0 || num_parameters_ < 0) {
    fail("The numbers of controls and parameters must be zero or more");
  }
  s.num_controls = std::max<Index>(num_controls_, 0);
  s.num_parameters = std::max<Index>(num_parameters_, 0);

  const auto expand = [&](const std::string& what, const Bounds& bounds,
                          Index size, Eigen::VectorXd* lower,
                          Eigen::VectorXd* upper) {
    if (!bounds.lower.Fits(size) || !bounds.upper.Fits(size)) {
      fail(what, ": bounds must be one number or have size ", size);
      return;
    }
    *lower = bounds.lower.Expand(size);
    *upper = bounds.upper.Expand(size);
  };
  expand("State", state_bounds_, s.state->point_size(), &s.x_lower, &s.x_upper);
  expand("Controls", control_bounds_, s.num_controls, &s.u_lower, &s.u_upper);

  const auto validate = [&](const std::string& what, const StageTerm& term) {
    if (term.size() < 0) fail(what, " has a negative size");
    if (absl::Status fits = term.Validate(s); !fits.ok()) {
      fail(what, ": ", fits.message());
    }
  };

  if (has_dynamics_) {
    s.next_state = next_state_ == nullptr ? s.state : next_state_;
    if (dynamics_ == nullptr) {
      fail("The dynamics are null");
    } else if (absl::Status fits = dynamics_->Validate(s); !fits.ok()) {
      fail("The dynamics: ", fits.message());
    } else if (dynamics_->size() != s.next_state->point_size()) {
      fail("The dynamics have ", dynamics_->size(),
           " outputs, but points of the next state have size ",
           s.next_state->point_size());
    } else {
      if (!dynamics_->has_jacobian()) s.dynamics_jacobian = kDifference;
      s.dynamics_hessian =
          dynamics_->has_hessian() ? DerivativeSource::kAnalytic : kDifference;
    }
    terms.dynamics = dynamics_;
  }

  for (const ResidualTerm& residual : residuals_) {
    ResidualGroup group{.name = residual.name, .loss = residual.loss};
    if (residual.term == nullptr) {
      fail("Residual ", residual.name, " is null");
    } else {
      validate("Residual " + residual.name, *residual.term);
      group.size = std::max<Index>(residual.term->size(), 0);
      if (!residual.term->has_jacobian()) group.jacobian = kDifference;
      if (residual.term->has_hessian()) {
        group.hessian = DerivativeSource::kAnalytic;
      }
    }
    s.residuals.push_back(std::move(group));
    terms.residuals.push_back(residual.term);
  }

  for (const NamedTerm& cost : costs_) {
    if (cost.term == nullptr) {
      fail("Cost ", cost.name, " is null");
      continue;
    }
    validate("Cost " + cost.name, *cost.term);
    if (cost.term->size() != 1) {
      fail("Cost ", cost.name, " must have size 1, not ", cost.term->size(),
           "; use AddResidual for a sum of squares");
    }
    // Costs are one function to the solver. If one of them needs differences,
    // the sum has their error anyway.
    if (!cost.term->has_jacobian()) s.cost_gradient = kDifference;
    if (!s.cost_hessian.has_value()) {
      s.cost_hessian = DerivativeSource::kAnalytic;
    }
    if (!cost.term->has_hessian()) s.cost_hessian = kDifference;
    terms.costs.push_back(cost.term);
  }

  for (const ConstraintTerm& constraint : constraints_) {
    ConstraintGroup group{.name = constraint.name, .soft = constraint.soft};
    if (constraint.term == nullptr) {
      fail("Constraint ", constraint.name, " is null");
    } else {
      validate("Constraint " + constraint.name, *constraint.term);
      expand(absl::StrCat("Constraint ", constraint.name), constraint.bounds,
             std::max<Index>(constraint.term->size(), 0), &group.lower,
             &group.upper);
      if (!constraint.term->has_jacobian()) group.jacobian = kDifference;
      if (!constraint.term->has_hessian()) group.hessian = kDifference;
    }
    s.constraint_hessian = DerivativeSource::kAnalytic;
    s.constraints.push_back(std::move(group));
    terms.constraints.push_back(constraint.term);
  }
  return std::make_unique<TermStage>(std::move(s), std::move(terms), shared_,
                                     std::move(status));
}

}  // namespace slop
