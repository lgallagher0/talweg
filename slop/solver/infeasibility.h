// Tells whether constraints cannot be satisfied, for methods that do not find
// out by themselves.

#pragma once

#include <vector>

#include "slop/solver/strategies.h"

namespace slop {

// An error has improved only if it falls below this share of its earlier value.
inline constexpr double kStallReduction = 0.9;

// Works on the point, the evaluator and the KKT solver of a SolverState, which
// must outlive it and whose pointers may change.
class InfeasibilityTest {
 public:
  explicit InfeasibilityTest(SolverState* state) : state_(*state) {}

  // At the start of a solve.
  void Reset() { stalls_ = 0; }

  enum class Look {
    kStalled,        // The violation has stopped falling.
    kWithoutMoving,  // The same, but leave the current point alone.
    kAtLast,         // The method cannot go on.
  };
  // Whether the constraints cannot be satisfied near the current point. Penalty
  // methods end outside the bounds of variables, where a stationary violation
  // proves nothing, so this looks at the closest point inside. If the answer is
  // yes, that becomes the current point. Once penalties cannot grow, and always
  // for methods without penalties, it looks for the least violation nearby.
  bool Show(Look look);

  // At a stationary point of the violation, whether it is a minimum and not a
  // saddle. True without a linear solver. Needs the derivatives of `point`.
  bool CurvesUp(const Point& point);

  // Moves a point to one that satisfies the constraints, without looking at the
  // objective. False if it finds none. Leaves the derivatives of some other
  // point behind.
  bool FindFeasiblePoint(Point* point);

  // The smallest limit of an augmented Lagrangian, or infinity without one.
  double MaxPenalty() const;

 private:
  enum class Reduction { kFeasible, kStationary, kGaveUp };

  Reduction ReduceViolation(Point* point, double enough);
  void BuildSystem(const Point& point, KktSystem* system,
                   Eigen::VectorXd* gradient);
  bool IsStationary(const Point& point, const KktResiduals& residuals);
  bool PenaltiesAreExhausted();

  SolverState& state_;
  int stalls_ = 0;   // Calls of Show without kAtLast in this solve.
  Point projected_;  // The current point, moved inside the bounds.
  Eigen::VectorXd weights_;
  Eigen::VectorXd gradient_;
};

// Fills state.lagrangian_gradient and returns the residuals of `point`, whose
// derivatives are in the evaluator.
KktResiduals UpdateResiduals(const Point& point, SolverState* state);

}  // namespace slop
