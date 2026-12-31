#include <memory>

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
  MatrixRef lift(memory.data() + coordinates.size(), at.x.size(), nx,
                 at.x.size());
  state.IntegrateJacobian(at.x, lift);
  jacobian.dense().leftCols(nx).noalias() =
      coordinates.leftCols(at.x.size()) * lift.dense();
  jacobian.dense().rightCols(rest) = coordinates.rightCols(rest);
}

namespace {

// One step in the chart d = Difference(base, x). The solver's variables
// enter through the base, controls and parameters. The local initial d is zero.
class LocalRate final : public StageTerm {
 public:
  LocalRate(const Manifold& state, const StageTerm& rate, bool acceleration,
            const ConstVectorRef& base, const StagePoint& at)
      : state_(state),
        rate_(rate),
        acceleration_(acceleration),
        base_(base),
        at_(at) {}

  Index size() const override { return state_.tangent_size(); }

  void Evaluate(const StagePoint&, const SharedValues& data, VectorRef out,
                MatrixRef* jacobian) const override {
    const Index n = size(), m = rate_.size();
    // Stages with other controls use the same scratch, so what depends on
    // their number must not be a matrix that is resized.
    const Index cols = jacobian ? jacobian->cols() - n : 0;
    Scratch<double> memory(n + n * cols);
    Interval::Vector velocity(memory.data(), n);
    Interval::Matrix df(memory.data() + n, n, cols);
    if (acceleration_) velocity.head(m) = at_.x.tail(m);

    Scratch<Derivatives> scratch(1);
    auto& [a, b, by_base, by_x, lu] = scratch[0];
    a.resize(n, n);
    b.resize(n, n);
    if (jacobian) {
      df.setZero();
      if (acceleration_) df.block(0, m, m, m).setIdentity();
      EvaluateTangent(state_, rate_, at_, data, velocity.tail(m),
                      MatrixRef(df.data() + n - m, m, cols, n));
    } else {
      rate_.Evaluate(at_, data, velocity.tail(m), nullptr);
    }

    // d' = D_2 Difference(base, x) f(x). In particular a body angular
    // velocity is generally not the derivative of a rotation vector.
    state_.DifferenceJacobians(base_, at_.x, a, b);
    out.noalias() = b * velocity;
    if (!jacobian) return;

    // Differentiate the change of frame alone, holding the velocity fixed.
    // The user function and its Jacobian are evaluated once.
    by_base.resize(n, n);
    by_x.resize(n, n);
    state_.DifferenceRateJacobians(base_, at_.x, velocity, by_base, by_x);
    by_x.noalias() += b * df.leftCols(n);
    // dd = A dbase + B dx. Local columns are [d, u, p, base].
    auto j = jacobian->dense();
    lu.compute(b.transpose());
    SolveIntervalSystem(lu, by_x.transpose(), j.leftCols(n).transpose());
    j.rightCols(n) = by_base;
    j.rightCols(n).noalias() -= j.leftCols(n) * a;
    j.middleCols(n, cols - n).noalias() = b * df.rightCols(cols - n);
  }

 private:
  const Manifold& state_;
  const StageTerm& rate_;
  bool acceleration_;
  ConstVectorRef base_;
  StagePoint at_;
  struct Derivatives {
    Eigen::MatrixXd a, b, by_base, by_x;
    Eigen::PartialPivLU<Eigen::MatrixXd> lu;
  };
};

}  // namespace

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
  const LocalRate rate(*state_, *rate_, is_acceleration_, base, inside);
  // The local interval borrows the rate for the duration of this call.
  const std::shared_ptr<const StageTerm> borrowed(
      std::shared_ptr<const StageTerm>(), &rate);
  const bool semi = scheme_ == Scheme::kSemiImplicitEuler;
  Interval step(borrowed, h_.ScaledBy(1.0 / steps_),
                semi ? Scheme::kEuler : scheme_, 1, false);
  const Index cols = pass.n + nx;
  const bool derivatives = differentiate || is_implicit();
  Scratch<double> memory(Pass::Size(step, cols, derivatives));
  const Pass local(step, cols, derivatives, memory.data());
  const StagePoint origin{at.index, zero, at.u, at.parameters};
  struct Output {
    Eigen::MatrixXd a, b;
    Factors lu;
  };
  Scratch<Output> output(1);
  Scratch<double> right(differentiate ? nx * pass.n : 0);
  Matrix rhs(right.data(), nx, pass.n);
  auto& [a, b, lu] = output[0];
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
    for (Index i = 1; i <= tableau_.size; ++i) {
      const Index e = first + i;
      // Semi-implicit Euler advances q with the updated velocity.
      if (semi) {
        const Index m = nx / 2;
        local.Point(i).head(m) += StepSize(at) * local.Point(i).tail(m);
        if (differentiate) {
          auto d = local.PointJacobian(i);
          d.topRows(m) += StepSize(at) * d.bottomRows(m);
          if (h_.is_variable())
            d.col(h_.Column(origin)).head(m) +=
                (h_.factor() / steps_) * local.Point(i).tail(m);
        }
      }
      state_->Integrate(base, local.Point(i), pass.Point(e));
      if (!differentiate) continue;
      a.resize(nx, nx);
      b.resize(nx, nx);
      state_->DifferenceJacobians(base, pass.Point(e), a, b);
      const auto d = local.PointJacobian(i);
      // B dx = dd - A dbase, with dbase from the previous step.
      a -= d.rightCols(nx);
      rhs.noalias() = -a * pass.PointJacobian(first);
      rhs.rightCols(rest) += d.middleCols(nx, rest);
      lu.compute(b);
      SolveIntervalSystem(lu, rhs, pass.PointJacobian(e));
    }
  }
}

}  // namespace slop
