// A motion described in continuous time, cut into stages.
//
//   Phase swing(Euclidean(2), /*num_controls=*/1);
//   swing.SetRate(Autodiff(2, rate));                          // x' = f(x, u)
//   swing.AddCost("effort", Autodiff(1, effort));              // Per second.
//   swing.AddConstraint("speed", Autodiff(1, speed), {.upper = 3.0});
//   swing.AddStages({.intervals = 20, .duration = 4.0, .steps = 5}, &problem);
//   problem.AddStage(goal.Build());
//
// Each interval is one stage, with a control that is held. The solver chooses
// the state at its start and the control. The states inside follow from these:
//
//   solver's variables   x0,u0              x1,u1              x2,u2
//                        |----.----.----.----|----.----.----.----|
//   computed inside           ^    ^    ^         ^    ^    ^
//
// Costs and constraints count at all of these points. More `steps` therefore
// make a motion more accurate and better checked, and cost only evaluations.
// More `intervals` give more freedom to the control, and a larger problem.

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "talweg/core/types.h"
#include "talweg/problem/bounds.h"
#include "talweg/problem/integrate.h"
#include "talweg/problem/loss.h"
#include "talweg/problem/manifold.h"
#include "talweg/problem/ocp_problem.h"
#include "talweg/problem/stage.h"
#include "talweg/problem/terms.h"

namespace talweg {

struct Grid {
  int intervals = 1;
  // Of the whole phase: a number, or StepLength::Parameter(i) for a parameter
  // that the solver chooses. Give that one a positive lower bound.
  StepLength duration = 1.0;
  // Relative lengths of the intervals. Empty means that all are equal.
  std::vector<double> spacing = {};

  Scheme scheme = Scheme::kRk4;
  int steps = 1;  // Of the scheme, in each interval.
  // Costs and constraints count at this many points of an interval, evenly
  // spread from its start. Has to divide `steps`. 0 means at every step, and
  // for kRadau5 also at the points that it solves for, three in each step.
  int points = 0;
};

// Collects the functions of one phase and makes stages of them. It is not
// needed after that. For several phases, one after the other, call AddStages of
// each. What holds at the end belongs in a last stage, from a StageBuilder.
//
// Terms are those of a StageBuilder, with derivatives with respect to the state
// they are given, inside an interval or not. The state has to be a plain
// vector. As there, mistakes are reported by the stages' Validate().
class Phase {
 public:
  using Term = std::shared_ptr<const StageTerm>;

  Phase(std::shared_ptr<const Manifold> state, Index num_controls,
        Index num_parameters = 0);

  // x' = rate(x, u), or q'' = acceleration with x = [q, v]. See Integrate and
  // IntegrateAcceleration.
  void SetRate(Term rate);
  void SetAcceleration(Term acceleration);
  template <typename F>
  void SetAcceleration(AutodiffFunction<F> acceleration) {
    SetAcceleration(Term(Autodiff(
        acceleration.size,
        integrate_internal::SplitState<F>{std::move(acceleration.function)})));
  }

  // Costs per unit of time. Their integral is the sum over the points, with the
  // weights of the trapezoidal rule, of Euler's method for its schemes, or of
  // kRadau5 at its own points.
  // With a variable duration, residuals can only use LeastSquares.
  void AddCost(std::string name, Term cost);
  void AddResidual(std::string name, Term residual, Loss loss = LeastSquares{});

  // Holds at every point. The end of an interval is the start of the next one,
  // so it is not checked twice. The end of the phase belongs to the stage after
  // it: nothing is checked there unless that stage says so.
  //
  // A soft constraint pays at each point and not per unit of time. This suits
  // limits that are touched for an instant, but the same weight pushes harder
  // when there are more points.
  void AddConstraint(std::string name, Term constraint, Bounds bounds,
                     std::optional<Penalty> soft = std::nullopt);
  void SetStateBounds(Bounds bounds);
  void SetControlBounds(Bounds bounds);

  // As for StageBuilder. Computed exactly once for each state at which anything
  // is evaluated. All terms there read it, the rate included.
  template <typename T>
  Shared<T> Share(T value) {
    shared_.slots.push_back(
        std::make_unique<SharedValues::TypedSlot<T>>(std::move(value)));
    return Shared<T>(static_cast<Index>(shared_.slots.size()) - 1);
  }

  void AddStages(const Grid& grid, OcpProblem* problem) const;

 private:
  struct Residual {
    std::string name;
    Term term;
    Loss loss;
  };
  struct Constraint {
    std::string name;
    Term term;
    Bounds bounds;
    std::optional<Penalty> soft;
  };

  std::unique_ptr<Stage> Build(const Grid& grid, double share) const;

  std::shared_ptr<const Manifold> state_;
  Index num_controls_;
  Index num_parameters_;
  Term rate_;
  bool is_acceleration_ = false;
  std::vector<std::pair<std::string, Term>> costs_;
  std::vector<Residual> residuals_;
  std::vector<Constraint> constraints_;
  Bounds state_bounds_;
  Bounds control_bounds_;
  SharedValues shared_;
};

}  // namespace talweg
