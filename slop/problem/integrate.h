// From a differential equation to the step between two stages.
//
//   auto rate = [](auto&& x, auto&& u, auto&& dx) { ... };
//   stage.SetDynamics(Integrate(Autodiff(4, rate), 0.05));
//
//   auto acceleration = [](auto&& q, auto&& v, auto&& u, auto&& a) { ... };
//   stage.SetDynamics(IntegrateAcceleration(Autodiff(2, acceleration), 0.05));

#pragma once

#include <memory>
#include <type_traits>
#include <utility>

#include "absl/status/status.h"
#include "slop/core/types.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/stage.h"
#include "slop/problem/structure.h"
#include "slop/problem/terms.h"

namespace slop {

enum class Scheme {
  kEuler,              // Order 1: x + h f(x, u).
  kSemiImplicitEuler,  // Order 1: v' = v + h a, then q' = q + h v'.
  kHeun,               // Order 2, with two evaluations.
  kRk4,                // Order 4, with four evaluations.
  // Order 5, for stiff dynamics: those with a part that settles much faster
  // than a step, such as a motor's current. The others then need tiny steps.
  // Solves for three states in each step with Newton's method, so the rate has
  // to supply a Jacobian. If that fails, the next state is NaN.
  kRadau5,
};

// How long an interval lasts: a number, or a multiple of a variable. With a
// parameter T for the whole duration of 80 intervals, Parameter(0, 1.0 / 80).
class StepLength {
 public:
  StepLength(double value) : factor_(value) {}  // NOLINT: implicit.
  static StepLength Parameter(Index index, double factor = 1.0) {
    return StepLength(Kind::kParameter, index, factor);
  }
  // For intervals with lengths of their own.
  static StepLength Control(Index index, double factor = 1.0) {
    return StepLength(Kind::kControl, index, factor);
  }

  bool is_variable() const { return kind_ != Kind::kNumber; }
  double Value(const StagePoint& at) const {
    return kind_ == Kind::kParameter ? factor_ * at.parameters[index_]
           : kind_ == Kind::kControl ? factor_ * at.u[index_]
                                     : factor_;
  }
  // For a variable length: the variable's column in a Jacobian, and the
  // derivative of the length with respect to it.
  Index Column(const StagePoint& at) const {
    return at.x.size() + index_ + (kind_ == Kind::kParameter ? at.u.size() : 0);
  }
  double factor() const { return factor_; }
  bool is_control() const { return kind_ == Kind::kControl; }
  StepLength ScaledBy(double share) const {
    return StepLength(kind_, index_, share * factor_);
  }

  // An error if the variable does not exist.
  absl::Status Validate(const StageStructure& stage) const;

 private:
  enum class Kind { kNumber, kParameter, kControl };
  StepLength(Kind kind, Index index, double factor)
      : kind_(kind), index_(index), factor_(factor) {}

  Kind kind_ = Kind::kNumber;
  Index index_ = 0;
  double factor_;
};

// The state after an interval of length h in which x' = rate(x, u) and u is
// constant. The interval is divided into `steps` equal steps.
//
// The rate is a tangent vector at x. Its Jacobian is propagated through the
// steps, and for Euclidean states its Hessian too. On a manifold the solver
// finds the Hessian of the whole interval by finite differences. The rate can
// read Shared values only with a single step of an Euler method, since
// everything else also evaluates it between the stages. Phase has no such
// limit.
std::shared_ptr<const StageTerm> Integrate(
    std::shared_ptr<const StageTerm> rate, StepLength h,
    Scheme scheme = Scheme::kRk4, int steps = 1);

// The same for q'' = acceleration, with the state x = [q, v]. A StageTerm gets
// this x. A function in Autodiff gets its parts: function(q, v, u, a) or
// function(q, v, u, parameters, a). For a configuration Q with m tangent
// coordinates, use Product({Q, Euclidean(m)}) and return m accelerations.
std::shared_ptr<const StageTerm> IntegrateAcceleration(
    std::shared_ptr<const StageTerm> acceleration, StepLength h,
    Scheme scheme = Scheme::kSemiImplicitEuler, int steps = 1);

// h times a cost per unit of time. For residuals, h belongs in the weight.
std::shared_ptr<const StageTerm> RunningCost(
    std::shared_ptr<const StageTerm> cost, StepLength h);

// ---- Implementation ----

namespace integrate_internal {

// A function of q and v as one of x.
template <typename F>
struct SplitState {
  template <typename T>
  using Vector = autodiff_internal::Input<T>;
  template <typename T>
  using Out = autodiff_internal::Output<T>;
  template <typename T>
  static constexpr bool kTakesParameters =
      std::is_invocable_v<const F&, Vector<T>&, Vector<T>&, Vector<T>&,
                          Vector<T>&, Out<T>&>;
  static_assert(
      kTakesParameters<double> ||
          std::is_invocable_v<const F&, Vector<double>&, Vector<double>&,
                              Vector<double>&, Out<double>&>,
      "An acceleration needs function(q, v, u, out) or "
      "function(q, v, u, parameters, out)");

  template <typename T>
  void operator()(Vector<T>& x, Vector<T>& u, Out<T>& out) const
    requires(!kTakesParameters<T>)
  {
    const Index n = x.size() - out.size();
    Vector<T> q(x.data(), n), v(x.data() + n, out.size());
    function(q, v, u, out);
  }
  template <typename T>
  void operator()(Vector<T>& x, Vector<T>& u, Vector<T>& p, Out<T>& out) const
    requires(kTakesParameters<T>)
  {
    const Index n = x.size() - out.size();
    Vector<T> q(x.data(), n), v(x.data() + n, out.size());
    function(q, v, u, p, out);
  }

  F function;
};

}  // namespace integrate_internal

template <typename F>
std::shared_ptr<const StageTerm> IntegrateAcceleration(
    AutodiffFunction<F> acceleration, StepLength h,
    Scheme scheme = Scheme::kSemiImplicitEuler, int steps = 1) {
  const std::shared_ptr<const StageTerm> term = Autodiff(
      acceleration.size,
      integrate_internal::SplitState<F>{std::move(acceleration.function)});
  return IntegrateAcceleration(term, h, scheme, steps);
}

}  // namespace slop
