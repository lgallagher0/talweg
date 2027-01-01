#include <memory>
#include <utility>
#include <vector>

#include "slop/problem/interval.h"

namespace slop {
using autodiff_internal::Scratch;

void EvaluateTangent(const Manifold& state, const StageTerm& term,
                     const StagePoint& at, const SharedValues& shared,
                     VectorRef values, MatrixRef jacobian) {
  if (state.is_euclidean() || !term.uses_coordinates()) {
    term.Evaluate(at, shared, values, &jacobian);
    return;
  }
  const Index nx = state.tangent_size(), rest = jacobian.cols() - nx;
  Scratch<double> memory(values.size() * (at.x.size() + rest) +
                         at.x.size() * nx);
  MatrixRef ref(memory.data(), values.size(), at.x.size() + rest,
                values.size());
  auto coordinates = ref.dense();
  coordinates.setZero();
  term.Evaluate(at, shared, values, &ref);
  auto out = jacobian.dense();
  state.ForEachPart([&](const Manifold& part, Index point, Index step) {
    const Index size = part.point_size();
    const auto by_point = coordinates.middleCols(point, size);
    auto by_step = out.middleCols(step, part.tangent_size());
    if (part.is_euclidean()) {
      by_step = by_point;
      return;
    }
    MatrixRef lift(memory.data() + coordinates.size(), size, by_step.cols(),
                   size);
    lift.dense().setZero();
    part.IntegrateJacobian(at.x.segment(point, size), lift);
    by_step.noalias() = by_point * lift.dense();
  });
  out.rightCols(rest) = coordinates.rightCols(rest);
}

namespace {

// A and B, the derivatives of d = Difference(base, x) in one curved part by
// base and x. Kept at the index of its number of steps, so that none changes
// its size and allocates.
struct Chart {
  Eigen::MatrixXd a, b;
  Eigen::PartialPivLU<Eigen::MatrixXd> lu;
};

// One step in the chart d = Difference(base, x). The solver's variables
// enter through the base, controls and parameters. The local initial d is zero.
//
// In a Euclidean part x = base + d, so moving the base is the same as moving
// the initial d. Only the base of curved parts needs columns of its own. Those
// of the Jacobian are [d, u, p, base of the curved parts].
class LocalRate final : public StageTerm {
 public:
  LocalRate(const Manifold& state, const std::vector<Interval::Curved>& curved,
            Index num_curved, const StageTerm& rate, bool acceleration,
            const ConstVectorRef& base, const StagePoint& at)
      : state_(state),
        curved_(curved),
        num_curved_(num_curved),
        rate_(rate),
        acceleration_(acceleration),
        base_(base),
        at_(at) {}

  Index size() const override { return state_.tangent_size(); }

  void Evaluate(const StagePoint&, const SharedValues& data, VectorRef out,
                MatrixRef* jacobian) const override {
    const Index m = rate_.size(), first = size() - m;
    if (acceleration_) out.head(m) = at_.x.tail(m);
    const Index cols = jacobian ? jacobian->cols() : 0;
    if (jacobian) {
      if (acceleration_) jacobian->dense().block(0, m, m, m).setIdentity();
      EvaluateTangent(state_, rate_, at_, data, out.tail(m),
                      jacobian->Block(first, 0, m, cols - num_curved_));
    } else {
      rate_.Evaluate(at_, data, out.tail(m), nullptr);
    }

    Scratch<Chart> charts(size() + 1);
    for (const auto& [part, point, step, column] : curved_) {
      const Index k = part->tangent_size();
      auto& [a, b, lu] = charts[k];
      const auto from = base_.segment(point, part->point_size());
      const auto to = at_.x.segment(point, part->point_size());
      Scratch<double> memory(k * (1 + cols + size() + 2 * k));
      Interval::Vector velocity(memory.data(), k);
      velocity = out.segment(step, k);

      // d' = D_2 Difference(base, x) f(x). In particular a body angular
      // velocity is generally not the derivative of a rotation vector.
      a.setZero(k, k);
      b.setZero(k, k);
      part->DifferenceJacobians(from, to, a, b);
      out.segment(step, k).noalias() = b * velocity;
      if (!jacobian) continue;

      // Differentiate the change of frame alone, holding the velocity fixed.
      // The user function and its Jacobian are evaluated once.
      Interval::Matrix rows(memory.data() + k, k, cols);
      Interval::Matrix columns(rows.data() + rows.size(), size(), k);
      Interval::Matrix by_base(columns.data() + columns.size(), k, k);
      Interval::Matrix by_x(by_base.data() + k * k, k, k);
      by_base.setZero();
      by_x.setZero();
      part->DifferenceRateJacobians(from, to, velocity,
                                    MatrixRef(by_base.data(), k, k, k),
                                    MatrixRef(by_x.data(), k, k, k));
      auto j = jacobian->dense();
      rows = j.middleRows(step, k);
      j.middleRows(step, k).noalias() = b * rows;
      j.block(step, step, k, k) += by_x;
      // dd = A dbase + B dx.
      auto by_d = j.middleCols(step, k);
      auto by_part_base = j.middleCols(cols - num_curved_ + column, k);
      columns = by_d;
      lu.compute(b.transpose());
      SolveIntervalSystem(lu, columns.transpose(), by_d.transpose());
      by_part_base.noalias() = -by_d * a;
      by_part_base.middleRows(step, k) += by_base;
    }
  }

 private:
  const Manifold& state_;
  const std::vector<Interval::Curved>& curved_;
  Index num_curved_;
  const StageTerm& rate_;
  bool acceleration_;
  ConstVectorRef base_;
  StagePoint at_;
};

}  // namespace

void Interval::SetState(std::shared_ptr<const Manifold> state) {
  if (!state || state->is_euclidean()) return;
  state_ = std::move(state);
  curved_.clear();
  num_curved_ = 0;
  state_->ForEachPart([&](const Manifold& part, Index point, Index step) {
    if (part.is_euclidean() || part.tangent_size() == 0) return;
    curved_.push_back({&part, point, step, num_curved_});
    num_curved_ += part.tangent_size();
  });
}

void Interval::RunManifold(const StagePoint& at, SharedAt shared,
                           bool differentiate, const Pass& pass) const {
  const Index nx = pass.nx, rest = pass.n - nx;
  pass.Point(0) = at.x;
  if (differentiate) pass.PointJacobian(0).setIdentity();

  // Recenter at every substep. Keep the usual Runge-Kutta tableau and
  // Newton solve, adding columns for the dependence on the base point.
  Scratch<double> points(2 * point_size() + nx);
  Vector base(points.data(), point_size()),
      x(base.data() + point_size(), point_size());
  Vector zero(x.data() + point_size(), nx);
  zero.setZero();
  const StagePoint inside{at.index, x, at.u, at.parameters};
  const LocalRate rate(*state_, curved_, num_curved_, *rate_, is_acceleration_,
                       base, inside);
  // The local interval borrows the rate for the duration of this call.
  const std::shared_ptr<const StageTerm> borrowed(
      std::shared_ptr<const StageTerm>(), &rate);
  const bool semi = scheme_ == Scheme::kSemiImplicitEuler;
  Interval step(borrowed, h_.ScaledBy(1.0 / steps_),
                semi ? Scheme::kEuler : scheme_, 1, false);
  const Index cols = pass.n + num_curved_;
  const bool derivatives = differentiate || is_implicit();
  Scratch<double> memory(Pass::Size(step, cols, derivatives));
  const Pass local(step, cols, derivatives, memory.data());
  const StagePoint origin{at.index, zero, at.u, at.parameters};
  Scratch<Chart> charts(nx + 1);
  Scratch<double> copy(num_curved_ * cols);
  for (Index first = 0; first < num_evaluations(); first += tableau_.size) {
    base = pass.Point(first);
    step.largest_base_ = base.lpNorm<Eigen::Infinity>();
    // Populate the point for both the shared data and the rate.
    step.Run(
        origin,
        [&](Index e, const StagePoint& local_point) -> const SharedValues& {
          state_->Integrate(base, local_point.x, x);
          return shared(first + e, inside);
        },
        false, differentiate, local);
    for (Index i = is_implicit() ? 1 : tableau_.size; i <= tableau_.size; ++i) {
      const Index e = first + i;
      Matrix d = local.PointJacobian(i);
      // Semi-implicit Euler advances q with the updated velocity.
      if (semi) {
        const Index m = nx / 2;
        local.Point(i).head(m) += StepSize(at) * local.Point(i).tail(m);
        if (differentiate) {
          d.topRows(m) += StepSize(at) * d.bottomRows(m);
          // Only the change of the velocity was added to q. It does not have
          // the identity that the velocity has in these columns.
          d.block(0, m, m, m).diagonal().array() -= StepSize(at);
          if (h_.is_variable())
            d.col(h_.Column(origin)).head(m) +=
                (h_.factor() / steps_) * local.Point(i).tail(m);
        }
      }
      state_->Integrate(base, local.Point(i), pass.Point(e));
      if (!differentiate) continue;
      // B dx = dd - A dbase, where A = -I and B = I in Euclidean parts.
      for (const auto& [part, point, row, column] : curved_) {
        const Index k = part->tangent_size(), size = part->point_size();
        auto& [a, b, lu] = charts[k];
        a.setZero(k, k);
        b.setZero(k, k);
        part->DifferenceJacobians(base.segment(point, size),
                                  pass.Point(e).segment(point, size), a, b);
        d.middleCols(row, k) = d.middleCols(pass.n + column, k);
        d.block(row, row, k, k) -= a;
        Matrix rows(copy.data(), k, cols);
        rows = d.middleRows(row, k);
        lu.compute(b);
        SolveIntervalSystem(lu, rows, d.middleRows(row, k));
      }
      // Here dbase is the step at the end of the previous one.
      Matrix out = pass.PointJacobian(e);
      out.noalias() = d.leftCols(nx) * pass.PointJacobian(first);
      out.rightCols(rest) += d.middleCols(nx, rest);
    }
  }
}

}  // namespace slop
