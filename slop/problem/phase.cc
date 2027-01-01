#include "slop/problem/phase.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "slop/problem/interval.h"
#include "slop/problem/stage_builder.h"

namespace slop {
namespace {

using autodiff_internal::Scratch;
using Matrix = Interval::Matrix;
using Vector = Interval::Vector;
using Term = std::shared_ptr<const StageTerm>;

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

MatrixRef Ref(Matrix& m) {
  return MatrixRef(m.data(), m.rows(), m.cols(), m.rows());
}

SharedValues Copy(const SharedValues& shared) {
  SharedValues copy;
  for (const auto& slot : shared.slots) copy.slots.push_back(slot->Clone());
  return copy;
}

// A term where it counts: at one point, times a function of the length h.
struct Counted {
  Term term;
  Index point;
  double weight = 1.0;
  enum { kOne, kLength, kRootOfLength } factor = kOne;
};

class PhaseStage final : public Stage {
 public:
  struct Terms {
    std::vector<Counted> costs;
    std::vector<Counted> residuals;
    std::vector<Counted> constraints;
  };

  PhaseStage(StageStructure structure, absl::Status status, Interval interval,
             Terms terms, const SharedValues& shared)
      : structure_(std::move(structure)),
        status_(std::move(status)),
        interval_(std::move(interval)),
        terms_(std::move(terms)),
        nx_(structure_.state->tangent_size()),
        n_(nx_ + structure_.num_controls + structure_.num_parameters) {
    if (!status_.ok()) return;
    const Index num_points = interval_.num_evaluations() + 1;
    memory_ = Eigen::VectorXd::Zero(Interval::Pass::Size(interval_, n_, true));
    shared_state_.setConstant(structure_.state->point_size(), num_points, kNan);
    for (Index e = 0; e < num_points; ++e) shared_.push_back(Copy(shared));
  }
  PhaseStage(const PhaseStage& other)
      : structure_(other.structure_),
        status_(other.status_),
        interval_(other.interval_),
        terms_(other.terms_),
        nx_(other.nx_),
        n_(other.n_),
        memory_(other.memory_),
        shared_state_(other.shared_state_) {
    shared_state_.setConstant(kNan);
    for (const SharedValues& s : other.shared_) shared_.push_back(Copy(s));
  }

  const StageStructure& structure() const override { return structure_; }
  absl::Status Validate() const override { return status_; }
  std::unique_ptr<Stage> Clone() const override {
    return std::make_unique<PhaseStage>(*this);
  }

  void NewPoint(const StagePoint&) override {
    known_ = kNothing;
    shared_state_.setConstant(kNan);
  }

  double Cost(const StagePoint& at, VectorRef* gradient) override {
    double sum = 0.0;
    Scratch<double> memory(n_);
    Matrix row(memory.data(), 1, n_);
    MatrixRef ref = Ref(row);
    if (gradient != nullptr) gradient->setZero();
    for (const Counted& cost : terms_.costs) {
      double value = 0.0;
      Evaluate(cost, at, Vector(&value, 1),
               gradient == nullptr ? nullptr : &ref);
      sum += value;
      if (gradient != nullptr) *gradient += row.row(0).transpose();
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
    jacobian = interval_.rate().has_jacobian() ? jacobian : nullptr;
    const Interval::Pass pass = Pass(at, jacobian != nullptr);
    const Index end = interval_.num_evaluations();
    next_state = pass.Point(end);
    if (jacobian != nullptr) jacobian->dense() = pass.PointJacobian(end);
  }

  void LagrangianHessian(const StagePoint& at, const StageMultipliers& weights,
                         MatrixRef hessian) override {
    hessian.dense().setZero();
    Backward backward(*this, at, hessian);
    if (weights.cost_scale != 0.0) {
      const Eigen::Matrix<double, 1, 1> scale(weights.cost_scale);
      for (const Counted& cost : terms_.costs) backward.Add(cost, scale);
    }
    if (weights.constraints.size() > 0) {
      backward.AddAll(terms_.constraints, weights.constraints);
    }
    backward.Finish(weights.dynamics);
  }
  void ResidualHessian(const StagePoint& at, const ConstVectorRef& weights,
                       MatrixRef hessian) override {
    Backward backward(*this, at, hessian);
    backward.AddAll(terms_.residuals, weights);
    backward.Finish(Eigen::VectorXd());
  }

 private:
  enum Known { kNothing, kValues, kDerivatives };

  const SharedValues& SharedAt(Index e, const StagePoint& point) {
    // An implicit method moves its points until they fit.
    if (!shared_[e].slots.empty() && shared_state_.col(e) != point.x) {
      for (const auto& slot : shared_[e].slots) slot->Compute(point);
      shared_state_.col(e) = point.x;
    }
    return shared_[e];
  }

  // The states inside the interval, and their derivatives if asked for. Works
  // once per point of the solver.
  Interval::Pass Pass(const StagePoint& at, bool derivatives) {
    const Interval::Pass pass(interval_, n_, true, memory_.data());
    const Known wanted = derivatives ? kDerivatives : kValues;
    if (known_ < wanted) {
      interval_.Run(
          at,
          [this](Index e, const StagePoint& point) -> const SharedValues& {
            return SharedAt(e, point);
          },
          known_ != kNothing, derivatives, pass);
      known_ = wanted;
    }
    return pass;
  }

  StagePoint Inside(const StagePoint& at, const Interval::Pass& pass,
                    Index e) const {
    return {at.index, pass.Point(e), at.u, at.parameters};
  }

  // Of h, or of its root: the value and two derivatives by the variable that
  // sets h.
  struct Factor {
    double value = 1.0, first = 0.0, second = 0.0;
  };
  Factor FactorOf(const Counted& c, const StagePoint& at) const {
    const StepLength& length = interval_.length();
    if (c.factor == Counted::kOne) return {c.weight};
    const double h = length.Value(at);
    const double dh = length.is_variable() ? length.factor() : 0.0;
    if (c.factor == Counted::kLength) return {c.weight * h, c.weight * dh};
    const double root = std::sqrt(h);
    return {c.weight * root, c.weight * 0.5 * dh / root,
            -c.weight * 0.25 * dh * dh / (h * root)};
  }

  // The term by z. `values` are without the factor.
  void Differentiate(const Counted& c, const StagePoint& at,
                     const Interval::Pass& pass, VectorRef values,
                     Matrix by_arguments, Eigen::Ref<Eigen::MatrixXd> by_z) {
    const StagePoint inside = Inside(at, pass, c.point);
    by_arguments.setZero();
    MatrixRef ref = Ref(by_arguments);
    EvaluateTangent(*structure_.state, *c.term, inside,
                    SharedAt(c.point, inside), values, ref);
    if (c.point == 0) {
      by_z = by_arguments;
      return;
    }
    by_z.noalias() = by_arguments.leftCols(nx_) * pass.PointJacobian(c.point);
    by_z.rightCols(n_ - nx_) += by_arguments.rightCols(n_ - nx_);
  }

  void Evaluate(const Counted& c, const StagePoint& at, VectorRef values,
                MatrixRef* jacobian) {
    const Factor factor = FactorOf(c, at);
    // Otherwise the library uses finite differences, and ignores it.
    if (!interval_.rate().has_jacobian() || !c.term->has_jacobian()) {
      jacobian = nullptr;
    }
    const Interval::Pass pass = Pass(at, jacobian != nullptr && c.point > 0);
    if (jacobian == nullptr) {
      const StagePoint inside = Inside(at, pass, c.point);
      c.term->Evaluate(inside, SharedAt(c.point, inside), values, nullptr);
    } else {
      const Index m = values.size();
      Scratch<double> memory(m * n_);
      auto out = jacobian->dense();
      Differentiate(c, at, pass, values, Matrix(memory.data(), m, n_), out);
      if (c.factor != Counted::kOne) out *= factor.value;
      if (factor.first != 0.0) {
        out.col(interval_.length().Column(at) + nx_ - at.x.size()) +=
            factor.first * values;
      }
    }
    if (c.factor != Counted::kOne) values *= factor.value;
  }

  void EvaluateAll(const std::vector<Counted>& terms, const StagePoint& at,
                   VectorRef values, MatrixRef* jacobian) {
    Index row = 0;
    for (const Counted& c : terms) {
      const Index size = c.term->size();
      if (jacobian == nullptr) {
        Evaluate(c, at, values.segment(row, size), nullptr);
      } else {
        MatrixRef block = jacobian->Block(row, 0, size, n_);
        Evaluate(c, at, values.segment(row, size), &block);
      }
      row += size;
    }
  }

  // Second derivatives of a weighted sum of terms and of the next state. Every
  // term leaves its gradient at its point, and one pass back through the
  // interval turns all of them into second derivatives.
  class Backward {
   public:
    Backward(PhaseStage& stage, const StagePoint& at, MatrixRef hessian)
        : stage_(stage),
          at_(at),
          hessian_(hessian),
          pass_(stage.Pass(at, stage.interval_.has_hessian())),
          memory_(stage.nx_ * (stage.interval_.num_evaluations() + 1)),
          gradients_(memory_.data(), stage.nx_,
                     stage.interval_.num_evaluations() + 1) {
      gradients_.setZero();
    }

    void AddAll(const std::vector<Counted>& terms,
                const ConstVectorRef& weights) {
      Index row = 0;
      for (const Counted& c : terms) {
        Add(c, weights.segment(row, c.term->size()));
        row += c.term->size();
      }
    }

    void Add(const Counted& c, const ConstVectorRef& weights) {
      if (!stage_.interval_.has_hessian() || !c.term->has_hessian() ||
          (weights.array() == 0.0).all())
        return;
      const Index m = weights.size(), n = stage_.n_, nx = stage_.nx_;
      const Factor factor = stage_.FactorOf(c, at_);
      const StagePoint inside = stage_.Inside(at_, pass_, c.point);
      const SharedValues& shared = stage_.SharedAt(c.point, inside);
      auto out = hessian_.dense();
      Scratch<double> memory(2 * m + n + 2 * m * n + 2 * n * n);
      Vector scaled(memory.data(), m);
      Vector values(scaled.data() + m, m);
      Vector slope(values.data() + m, n);
      Matrix by_arguments(slope.data() + n, m, n);
      Matrix by_z(by_arguments.data() + m * n, m, n);
      Matrix inner(by_z.data() + m * n, n, n);
      Matrix product(inner.data() + n * n, n, n);
      scaled = factor.value * weights;
      if (c.point == 0) {
        c.term->AddHessian(inside, shared, scaled, hessian_);
        if (factor.first == 0.0) return;
      }
      stage_.Differentiate(c, at_, pass_, values, by_arguments, by_z);
      if (c.point > 0) {
        gradients_.col(c.point).noalias() +=
            by_arguments.leftCols(nx).transpose() * scaled;
        inner.setZero();
        c.term->AddHessian(inside, shared, scaled, Ref(inner));
        inner.triangularView<Eigen::StrictlyUpper>() = inner.transpose();
        const Matrix d_point = pass_.PointJacobian(c.point);
        product.noalias() = inner.leftCols(nx) * d_point;
        product.rightCols(n - nx) += inner.rightCols(n - nx);
        inner.noalias() = d_point.transpose() * product.topRows(nx);
        inner.bottomRows(n - nx) += product.bottomRows(n - nx);
        out.triangularView<Eigen::Lower>() += inner;
      }
      if (factor.first == 0.0) return;
      const Index column = stage_.interval_.length().Column(at_);
      slope.noalias() = factor.first * (by_z.transpose() * weights);
      out.row(column).head(column) += slope.head(column).transpose();
      out.col(column).tail(n - column) += slope.tail(n - column);
      out(column, column) +=
          slope[column] + factor.second * values.dot(weights);
    }

    // `weights` of the next state may be empty.
    void Finish(const ConstVectorRef& weights) {
      Scratch<double> memory(stage_.nx_);
      Vector end(memory.data(), stage_.nx_);
      end.setZero();
      if (weights.size() > 0) end = weights;
      if (!stage_.interval_.has_hessian() ||
          (end.isZero(0.0) && gradients_.isZero(0.0))) {
        return;
      }
      stage_.interval_.AddHessian(
          at_,
          [this](Index e, const StagePoint& point) -> const SharedValues& {
            return stage_.SharedAt(e, point);
          },
          pass_, end,
          [this](Index e, VectorRef gradient) {
            gradient += gradients_.col(e);
          },
          hessian_);
    }

   private:
    PhaseStage& stage_;
    const StagePoint& at_;
    MatrixRef hessian_;
    Interval::Pass pass_;
    Scratch<double> memory_;
    Matrix gradients_;  // With respect to each point.
  };

  StageStructure structure_;
  absl::Status status_;
  Interval interval_;
  Terms terms_;
  Index nx_;
  Index n_;
  Known known_ = kNothing;
  Eigen::VectorXd memory_;            // Of the pass.
  std::vector<SharedValues> shared_;  // One per point.
  Eigen::MatrixXd shared_state_;      // For which each was computed, or NaN.
};

// Stands for terms of a PhaseStage while a StageBuilder checks them. If the
// rate needs finite differences, so does everything that depends on states
// inside.
class Shape final : public StageTerm {
 public:
  Shape(Term term, const Interval& interval, Index copies)
      : term_(std::move(term)),
        copies_(copies),
        has_jacobian_(term_->has_jacobian() && interval.rate().has_jacobian()),
        has_hessian_(term_->has_hessian() && interval.has_hessian()) {}
  Index size() const override { return copies_ * term_->size(); }
  bool has_jacobian() const override { return has_jacobian_; }
  bool has_hessian() const override { return has_hessian_; }
  absl::Status Validate(const StageStructure& stage) const override {
    return term_->Validate(stage);
  }
  void Evaluate(const StagePoint&, const SharedValues&, VectorRef,
                MatrixRef*) const override {}

 private:
  Term term_;
  Index copies_;
  bool has_jacobian_;
  bool has_hessian_;
};

// Some entries of the state.
class Entries final : public StageTerm {
 public:
  explicit Entries(std::vector<Index> entries) : entries_(std::move(entries)) {}
  Index size() const override { return static_cast<Index>(entries_.size()); }
  bool uses_coordinates() const override { return true; }
  bool has_hessian() const override { return true; }  // Zero.
  void Evaluate(const StagePoint& at, const SharedValues&, VectorRef values,
                MatrixRef* jacobian) const override {
    for (Index i = 0; i < size(); ++i) {
      values[i] = at.x[entries_[i]];
      if (jacobian != nullptr) (*jacobian)(i, entries_[i]) = 1.0;
    }
  }

 private:
  std::vector<Index> entries_;
};

Eigen::VectorXd Repeat(const BoundValue& bound, Index size, Index copies) {
  // A wrong size is an error already.
  if (!bound.Fits(size)) return bound.Expand(size);
  return bound.Expand(size).replicate(copies, 1);
}

}  // namespace

Phase::Phase(std::shared_ptr<const Manifold> state, Index num_controls,
             Index num_parameters)
    : state_(std::move(state)),
      num_controls_(num_controls),
      num_parameters_(num_parameters) {}

void Phase::SetRate(Term rate) {
  rate_ = std::move(rate);
  is_acceleration_ = false;
}
void Phase::SetAcceleration(Term acceleration) {
  rate_ = std::move(acceleration);
  is_acceleration_ = true;
}
void Phase::AddCost(std::string name, Term cost) {
  costs_.emplace_back(std::move(name), std::move(cost));
}
void Phase::AddResidual(std::string name, Term residual, Loss loss) {
  residuals_.push_back({std::move(name), std::move(residual), std::move(loss)});
}
void Phase::AddConstraint(std::string name, Term constraint, Bounds bounds,
                          std::optional<Penalty> soft) {
  constraints_.push_back(
      {std::move(name), std::move(constraint), std::move(bounds), soft});
}
void Phase::SetStateBounds(Bounds bounds) { state_bounds_ = std::move(bounds); }
void Phase::SetControlBounds(Bounds bounds) {
  control_bounds_ = std::move(bounds);
}

void Phase::AddStages(const Grid& grid, OcpProblem* problem) const {
  if (grid.spacing.empty()) {
    const int intervals = std::max(grid.intervals, 1);
    problem->AddStages(*Build(grid, 1.0 / intervals), intervals);
    return;
  }
  const double sum =
      std::accumulate(grid.spacing.begin(), grid.spacing.end(), 0.0);
  for (double length : grid.spacing) {
    problem->AddStage(Build(grid, length / sum));
  }
}

std::unique_ptr<Stage> Phase::Build(const Grid& grid, double share) const {
  absl::Status status;
  const auto fail = [&](const auto&... message) {
    if (status.ok()) {
      status = absl::InvalidArgumentError(absl::StrCat(message...));
    }
  };
  if (grid.intervals < 1) fail("A phase needs at least one interval");
  const int steps = std::max(grid.steps, 1);
  int points = grid.points == 0 ? steps : grid.points;
  if (points < 1 || steps % points != 0) {
    fail("The number of points, ", points, ", has to divide that of steps, ",
         steps);
    points = 1;
  }
  if (!grid.spacing.empty() &&
      static_cast<int>(grid.spacing.size()) != grid.intervals) {
    fail("The spacing has ", grid.spacing.size(), " lengths for ",
         grid.intervals, " intervals");
  }
  if (!(share * grid.duration.factor() > 0.0) ||
      !std::all_of(grid.spacing.begin(), grid.spacing.end(),
                   [](double length) { return length > 0.0; })) {
    fail("Every interval needs a positive length");
  }
  if (grid.duration.is_control()) {
    fail("The duration of a phase cannot be a control; use a parameter");
  }

  // The builder checks sizes and bounds, and says who supplies what.
  StageBuilder shape(state_, num_controls_, num_parameters_);
  const StepLength h = grid.duration.ScaledBy(share);
  Term rate = rate_;
  if (rate == nullptr) {
    fail("The rate is null");
    rate = std::make_shared<Entries>(std::vector<Index>());
  }
  Interval interval(rate, h, grid.scheme, grid.steps, is_acceleration_);
  interval.SetState(state_);
  shape.SetDynamics(
      is_acceleration_ ? IntegrateAcceleration(rate, h, grid.scheme, grid.steps)
                       : Integrate(rate, h, grid.scheme, grid.steps));

  Index stride =
      static_cast<Index>(steps / points) * interval.evaluations_per_step();
  // Euler's methods have order 1, and so does a sum over the starts of steps.
  const bool trapezoid = grid.scheme == Scheme::kHeun ||
                         grid.scheme == Scheme::kRk4 ||
                         grid.scheme == Scheme::kRadau5;
  // By default, Radau's method uses all of its own points.
  const bool all_points = interval.is_implicit() && grid.points == 0;
  const auto for_each_weight = [&](const auto& visit) {
    if (all_points) {
      for (Index e = 1; e <= interval.num_evaluations(); ++e) {
        const Index i = (e - 1) % interval.evaluations_per_step() + 1;
        visit(e, Interval::RadauWeight(i) / steps);
      }
      return;
    }
    for (int i = 0; i < points + (trapezoid ? 1 : 0); ++i) {
      const bool at_an_end = trapezoid && (i == 0 || i == points);
      visit(i * stride, (at_an_end ? 0.5 : 1.0) / points);
    }
  };

  if (all_points) {
    points = static_cast<int>(interval.num_evaluations());
    stride = 1;
  }

  PhaseStage::Terms terms;
  for (const auto& [name, cost] : costs_) {
    if (cost == nullptr) {
      shape.AddCost(name, Term());
      continue;
    }
    shape.AddCost(name, std::make_shared<Shape>(cost, interval, 1));
    for_each_weight([&](Index point, double weight) {
      terms.costs.push_back({cost, point, weight, Counted::kLength});
    });
  }
  for (const Residual& residual : residuals_) {
    if (residual.term == nullptr) {
      shape.AddResidual(residual.name, Term());
      continue;
    }
    if (h.is_variable() &&
        !std::holds_alternative<LeastSquares>(residual.loss)) {
      fail("Residual ", residual.name,
           ": with a variable duration, only LeastSquares can be integrated");
    }
    for_each_weight([&](Index point, double weight) {
      Loss loss = residual.loss;
      std::visit(
          [&](auto& l) {
            l.weight *= weight * (h.is_variable() ? 1.0 : h.factor());
          },
          loss);
      shape.AddResidual(residual.name,
                        std::make_shared<Shape>(residual.term, interval, 1),
                        loss);
      terms.residuals.push_back(
          {residual.term, point, 1.0,
           h.is_variable() ? Counted::kRootOfLength : Counted::kOne});
    });
  }
  for (const Constraint& c : constraints_) {
    if (c.term == nullptr) {
      shape.AddConstraint(c.name, Term(), c.bounds, c.soft);
      continue;
    }
    const Index size = c.term->size();
    if (!c.bounds.lower.Fits(size) || !c.bounds.upper.Fits(size)) {
      fail("Constraint ", c.name, ": bounds must be one number or have size ",
           size);
    }
    shape.AddConstraint(c.name,
                        std::make_shared<Shape>(c.term, interval, points),
                        {Repeat(c.bounds.lower, size, points),
                         Repeat(c.bounds.upper, size, points)},
                        c.soft);
    for (int i = 0; i < points; ++i) {
      terms.constraints.push_back({c.term, i * stride});
    }
  }
  shape.SetStateBounds(state_bounds_);
  shape.SetControlBounds(control_bounds_);
  // At the start of the interval they are bounds on variables, inside they are
  // constraints.
  const Index nx = state_ == nullptr ? 0 : state_->point_size();
  if (points > 1 && state_bounds_.lower.Fits(nx) &&
      state_bounds_.upper.Fits(nx)) {
    const Eigen::VectorXd lower = state_bounds_.lower.Expand(nx);
    const Eigen::VectorXd upper = state_bounds_.upper.Expand(nx);
    std::vector<Index> entries;
    for (Index i = 0; i < nx; ++i) {
      if (lower[i] > -kInfinity || upper[i] < kInfinity) entries.push_back(i);
    }
    if (!entries.empty()) {
      const Term term = std::make_shared<Entries>(entries);
      const Eigen::VectorXd low = lower(entries), high = upper(entries);
      shape.AddConstraint("state bounds",
                          std::make_shared<Shape>(term, interval, points - 1),
                          {Repeat(low, low.size(), points - 1),
                           Repeat(high, high.size(), points - 1)});
      for (int i = 1; i < points; ++i) {
        terms.constraints.push_back({term, i * stride});
      }
    }
  }

  const std::unique_ptr<Stage> built = shape.Build();
  if (status.ok()) status = built->Validate();
  return std::make_unique<PhaseStage>(built->structure(), std::move(status),
                                      std::move(interval), std::move(terms),
                                      shared_);
}

}  // namespace slop
