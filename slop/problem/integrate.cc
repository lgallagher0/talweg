#include "slop/problem/integrate.h"

#include <memory>
#include <utility>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "slop/problem/interval.h"

namespace slop {
namespace {

using autodiff_internal::Scratch;
using Matrix = Eigen::Map<Eigen::MatrixXd>;
using Vector = Eigen::Map<Eigen::VectorXd>;

MatrixRef Ref(Matrix& m) {
  return MatrixRef(m.data(), m.rows(), m.cols(), m.rows());
}

// The state at the end of an interval.
class StepTerm final : public StageTerm {
 public:
  explicit StepTerm(Interval interval) : interval_(std::move(interval)) {}

  StepTerm(const StepTerm& term, std::shared_ptr<const Manifold> state)
      : interval_(term.interval_) {
    interval_.SetState(state);
  }
  Index size() const override { return interval_.point_size(); }
  bool has_jacobian() const override { return interval_.rate().has_jacobian(); }
  bool has_hessian() const override { return interval_.has_hessian(); }
  absl::Status Validate(const StageStructure& stage) const override {
    return interval_.Validate(stage);
  }

  void Evaluate(const StagePoint& at, const SharedValues& shared,
                VectorRef values, MatrixRef* jacobian) const override {
    const Memory memory(interval_, at,
                        jacobian != nullptr || interval_.is_implicit());
    interval_.Run(at, SharedAtStart{shared}, false, jacobian != nullptr,
                  memory.pass);
    const Index end = interval_.num_evaluations();
    values = memory.pass.Point(end);
    if (jacobian != nullptr) {
      jacobian->dense() = memory.pass.PointJacobian(end);
    }
  }

  void AddHessian(const StagePoint& at, const SharedValues& shared,
                  const ConstVectorRef& weights,
                  MatrixRef hessian) const override {
    const bool all = interval_.HessianNeedsJacobians();
    const Memory memory(interval_, at, all);
    if (all) {
      interval_.Run(at, SharedAtStart{shared}, false, true, memory.pass);
    } else {
      memory.pass.Point(0) = at.x;
    }
    interval_.AddHessian(
        at, SharedAtStart{shared}, memory.pass, weights,
        [](Index, VectorRef) {}, hessian);
  }

 private:
  struct Memory {
    Memory(const Interval& interval, const StagePoint& at, bool differentiate)
        : Memory(interval,
                 interval.state_size() + at.u.size() + at.parameters.size(),
                 differentiate) {}
    Memory(const Interval& interval, Index n, bool differentiate)
        : scratch(Interval::Pass::Size(interval, n, differentiate)),
          pass(interval, n, differentiate, scratch.data()) {}
    Scratch<double> scratch;
    Interval::Pass pass;
  };

  // Shared values belong to the stage's own point, so only the first evaluation
  // may read them.
  struct SharedAtStart {
    const SharedValues& shared;
    const SharedValues& operator()(Index e, const StagePoint&) const {
      static const SharedValues kNone;
      return e == 0 ? shared : kNone;
    }
  };

  Interval interval_;
};

// h * cost(z).
class RunningCostTerm final : public StageTerm {
 public:
  RunningCostTerm(std::shared_ptr<const StageTerm> cost, StepLength h)
      : cost_(std::move(cost)), h_(h) {}

  Index size() const override { return cost_->size(); }
  bool has_jacobian() const override { return cost_->has_jacobian(); }
  bool has_hessian() const override { return cost_->has_hessian(); }
  bool uses_coordinates() const override { return cost_->uses_coordinates(); }
  absl::Status Validate(const StageStructure& stage) const override {
    if (absl::Status status = h_.Validate(stage); !status.ok()) return status;
    return cost_->Validate(stage);
  }

  void Evaluate(const StagePoint& at, const SharedValues& shared,
                VectorRef values, MatrixRef* jacobian) const override {
    const double h = h_.Value(at);
    cost_->Evaluate(at, shared, values, jacobian);
    if (jacobian != nullptr) {
      auto out = jacobian->dense();
      out *= h;
      if (h_.is_variable()) {
        out.col(Column(at, out.cols())) += h_.factor() * values;
      }
    }
    values *= h;
  }

  void AddHessian(const StagePoint& at, const SharedValues& shared,
                  const ConstVectorRef& weights,
                  MatrixRef hessian) const override {
    auto out = hessian.dense();
    const Index n = out.cols();
    const Index m = size();
    Scratch<double> memory(2 * m + m * n + n);
    Vector scaled(memory.data(), m);
    scaled = h_.Value(at) * weights;
    cost_->AddHessian(at, shared, scaled, hessian);
    if (!h_.is_variable()) return;
    Vector values(scaled.data() + m, m);
    Matrix jacobian(values.data() + m, m, n);
    Vector slope(jacobian.data() + m * n, n);
    jacobian.setZero();
    MatrixRef ref = Ref(jacobian);
    cost_->Evaluate(at, shared, values, &ref);
    slope.noalias() = h_.factor() * (jacobian.transpose() * weights);
    const Index column = Column(at, n);
    out.row(column).head(column) += slope.head(column).transpose();
    out.col(column).tail(n - column) += slope.tail(n - column);
    out(column, column) += slope[column];
  }

 private:
  // A curved state has fewer steps than coordinates, and this may be called
  // with either.
  Index Column(const StagePoint& at, Index cols) const {
    return h_.Column(at) + cols -
           (at.x.size() + at.u.size() + at.parameters.size());
  }

  std::shared_ptr<const StageTerm> cost_;
  StepLength h_;
};

}  // namespace

std::shared_ptr<const StageTerm> Interval::Bind(
    std::shared_ptr<const StageTerm> term,
    std::shared_ptr<const Manifold> state) {
  if (state && !state->is_euclidean()) {
    if (const auto* step = dynamic_cast<const StepTerm*>(term.get())) {
      return std::make_shared<StepTerm>(*step, state);
    }
  }
  return term;
}

absl::Status StepLength::Validate(const StageStructure& stage) const {
  if (!is_variable()) return absl::OkStatus();
  const bool is_control = kind_ == Kind::kControl;
  const Index count = is_control ? stage.num_controls : stage.num_parameters;
  if (index_ >= 0 && index_ < count) return absl::OkStatus();
  return absl::InvalidArgumentError(absl::StrCat(
      "the step length is ", is_control ? "control " : "parameter ", index_,
      ", but the stage has ", count));
}

std::shared_ptr<const StageTerm> Integrate(
    std::shared_ptr<const StageTerm> rate, StepLength h, Scheme scheme,
    int steps) {
  if (rate == nullptr) return nullptr;
  return std::make_shared<StepTerm>(
      Interval(std::move(rate), h, scheme, steps, false));
}

std::shared_ptr<const StageTerm> IntegrateAcceleration(
    std::shared_ptr<const StageTerm> acceleration, StepLength h, Scheme scheme,
    int steps) {
  if (acceleration == nullptr) return nullptr;
  return std::make_shared<StepTerm>(
      Interval(std::move(acceleration), h, scheme, steps, true));
}

std::shared_ptr<const StageTerm> RunningCost(
    std::shared_ptr<const StageTerm> cost, StepLength h) {
  if (cost == nullptr) return nullptr;
  return std::make_shared<RunningCostTerm>(std::move(cost), h);
}

}  // namespace slop
