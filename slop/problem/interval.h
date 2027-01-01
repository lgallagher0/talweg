// The states inside one interval of a control problem, by a Runge-Kutta method,
// and their derivatives. Internal: Integrate and Phase share it.
//
// The interval has `steps` equal steps, and points 0 to num_evaluations(). A
// step starts at every point k * evaluations_per_step(), and the last point is
// the state at the end. Explicit methods evaluate the rate at all points but
// the last. Radau's evaluates it at all but the first: the points of a step are
// those after its start, and the last of them is its end.
//
// Below, z = [x, u, p] are the variables of the stage, and D is a derivative
// with respect to z.

#pragma once

#include <memory>
#include <vector>

#include "Eigen/LU"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "slop/core/types.h"
#include "slop/problem/integrate.h"
#include "slop/problem/stage.h"
#include "slop/problem/terms.h"

namespace slop {

// Eigen's own solve() allocates for the permutation.
template <typename Right, typename Out>
void SolveIntervalSystem(const Eigen::PartialPivLU<Eigen::MatrixXd>& factors,
                         const Right& right, Out&& solution) {
  const auto& order = factors.permutationP().indices();
  for (Index i = 0; i < right.rows(); ++i) {
    solution.row(order[i]) = right.row(i);
  }
  const auto& lu = factors.matrixLU();
  lu.triangularView<Eigen::UnitLower>().solveInPlace(solution);
  lu.triangularView<Eigen::Upper>().solveInPlace(solution);
}

// Evaluate a term with state columns in tangent coordinates.
void EvaluateTangent(const Manifold& state, const StageTerm& term,
                     const StagePoint& at, const SharedValues& shared,
                     VectorRef values, MatrixRef jacobian);

class Interval {
 public:
  using Matrix = Eigen::Map<Eigen::MatrixXd>;
  using Vector = Eigen::Map<Eigen::VectorXd>;

  Interval(std::shared_ptr<const StageTerm> rate, StepLength h, Scheme scheme,
           int steps, bool is_acceleration);

  // Bind a copy of an integration term to its stage's state.
  static std::shared_ptr<const StageTerm> Bind(
      std::shared_ptr<const StageTerm> term,
      std::shared_ptr<const Manifold> state);
  void SetState(std::shared_ptr<const Manifold> state);
  bool has_hessian() const { return !state_ && rate_->has_hessian(); }
  Index point_size() const {
    return state_ ? state_->point_size() : state_size();
  }
  Index state_size() const {
    return is_acceleration_ ? 2 * rate_->size() : rate_->size();
  }
  const StageTerm& rate() const { return *rate_; }
  const StepLength& length() const { return h_; }
  bool is_implicit() const { return scheme_ == Scheme::kRadau5; }
  // The share of a step's integral that point i after its start stands for, for
  // i = 1 to 3. Only for Radau's method.
  static double RadauWeight(Index i);
  Index evaluations_per_step() const { return tableau_.size; }
  Index num_evaluations() const { return steps_ * tableau_.size; }
  absl::Status Validate(const StageStructure& stage) const;

  // A part of the state that is not Euclidean, and where its coordinates start:
  // in the point, in the step, and among the steps of all such parts.
  struct Curved {
    const Manifold* manifold;
    Index point;
    Index step;
    Index column;
  };

  // What a pass through the interval computes, in memory of the caller.
  class Pass {
   public:
    // `num_steps` is the size of z.
    static Index Size(const Interval& interval, Index num_steps,
                      bool with_derivatives);
    Pass(const Interval& interval, Index num_steps, bool with_derivatives,
         double* memory);

    Vector Point(Index e) const { return {At(e), points_}; }
    Vector Rate(Index e) const { return {At(e) + nx, nx}; }
    Matrix PointJacobian(Index e) const {
      return {At(e) + point_offset_, nx, n};
    }
    Matrix RateJacobian(Index e) const { return {At(e) + (2 + n) * nx, nx, n}; }
    // Of the rate's function, by its own arguments.
    Matrix FunctionJacobian(Index e) const {
      return {At(e) + (2 + 2 * n) * nx, m_, n};
    }

    const Index nx;
    const Index n;

   private:
    double* At(Index e) const { return memory_ + e * block_; }

    Index points_;
    Index point_offset_;
    Index m_;
    Index block_;
    double* memory_;
  };

  // The shared values to use at point e.
  using SharedAt =
      absl::FunctionRef<const SharedValues&(Index e, const StagePoint& point)>;

  // Finds the points and rates, and their derivatives if `differentiate`. The
  // pass needs room for derivatives in that case, and always with an implicit
  // method. If `points_are_known`, a run without derivatives has filled this
  // pass before. If a step cannot be solved, all points from there on are NaN.
  // On a manifold, an explicit method leaves out the points inside its steps.
  void Run(const StagePoint& at, SharedAt shared, bool points_are_known,
           bool differentiate, const Pass& pass) const;

  // Adds the lower triangle of the Hessian of
  //
  //   weights' (state at the end) + sum of functions of single points,
  //
  // without the second derivatives of those functions themselves. The functions
  // may depend on the starts of steps and, with an implicit method, on any
  // point. For each e > 0, `add_gradient` adds the gradient of the functions at
  // point e with respect to the state there. Needs a pass with derivatives,
  // except for a single evaluation over a fixed length, where the points are
  // enough.
  void AddHessian(
      const StagePoint& at, SharedAt shared, const Pass& pass,
      const ConstVectorRef& weights,
      absl::FunctionRef<void(Index e, VectorRef gradient)> add_gradient,
      MatrixRef hessian) const;
  bool HessianNeedsJacobians() const {
    return num_evaluations() > 1 || h_.is_variable() || is_implicit();
  }

 private:
  // Explicit methods in which each evaluation starts from the one before it:
  // Y_(i+1) = X + h link[i] f(Y_i), and the new state is
  // X + h / divisor * sum_i weight[i] f(Y_i).
  struct Tableau {
    int size;
    double link[3];
    double weight[4];
    double divisor;
  };
  static const Tableau kEuler;
  static const Tableau kHeun;
  static const Tableau kRk4;

  double StepSize(const StagePoint& at) const { return h_.Value(at) / steps_; }
  void EvaluateRate(const StagePoint& at, SharedAt shared, Index e,
                    bool differentiate, const Pass& pass) const;
  void ChainRate(Index e, const Pass& pass) const;

  // One step of Radau's method, from point `first`.
  using Factors = Eigen::PartialPivLU<Eigen::MatrixXd>;
  void FactorNewton(double h, Index first, const Pass& pass,
                    Factors& factors) const;
  bool SolveStep(const StagePoint& at, SharedAt shared, Index first,
                 const Pass& pass) const;
  void DifferentiateStep(const StagePoint& at, Index first,
                         const Pass& pass) const;

  void RunManifold(const StagePoint& at, SharedAt shared, bool differentiate,
                   const Pass& pass) const;
  std::shared_ptr<const Manifold> state_;
  std::vector<Curved> curved_;
  Index num_curved_ = 0;  // Steps of all of them.
  std::shared_ptr<const StageTerm> rate_;
  StepLength h_;
  Scheme scheme_;
  int steps_;
  bool is_acceleration_;
  Tableau tableau_;
  // The largest coordinate of the point that local states are relative to. Its
  // roundoff reaches the rates.
  double largest_base_ = 0.0;
};

}  // namespace slop
