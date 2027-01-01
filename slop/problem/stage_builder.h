#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "slop/core/types.h"
#include "slop/problem/bounds.h"
#include "slop/problem/loss.h"
#include "slop/problem/manifold.h"
#include "slop/problem/stage.h"
#include "slop/problem/terms.h"

namespace slop {

// Assembles a Stage from separate functions. Mistakes, such as bounds of the
// wrong size, are reported by the built stage's Validate(), and so by
// Solver::Create.
//
// The stage supplies every second derivative. Terms without a Hessian of their
// own get one by finite differences of their Jacobian, if the config asks.
// Residuals without one use Gauss-Newton instead.
class StageBuilder {
 public:
  using Term = std::shared_ptr<const StageTerm>;
  using Function = std::function<void(const StagePoint&, VectorRef)>;

  StageBuilder(std::shared_ptr<const Manifold> state, Index num_controls,
               Index num_parameters = 0);

  // The next state is on the same manifold as the state unless given.
  void SetDynamics(Term dynamics,
                   std::shared_ptr<const Manifold> next_state = nullptr);
  void SetDynamics(Index size, Function dynamics, FiniteDifference,
                   std::shared_ptr<const Manifold> next_state = nullptr);

  void AddResidual(std::string name, Term residual, Loss loss = LeastSquares{});
  void AddResidual(std::string name, Index size, Function residual,
                   FiniteDifference, Loss loss = LeastSquares{});

  // A term of size 1. Costs are one function to the solver: if one of them uses
  // finite differences, all do.
  void AddCost(std::string name, Term cost);
  void AddCost(std::string name, Function cost, FiniteDifference);

  void AddConstraint(std::string name, Term constraint, Bounds bounds,
                     std::optional<Penalty> soft = std::nullopt);
  void AddConstraint(std::string name, Index size, Function constraint,
                     FiniteDifference, Bounds bounds,
                     std::optional<Penalty> soft = std::nullopt);

  // One number counts for every entry of the state. Entries of a quaternion
  // cannot have bounds: use one number per entry, infinite ones there. On the
  // first stage, fixed entries of the initial state ignore their bounds.
  void SetStateBounds(Bounds bounds);
  void SetControlBounds(Bounds bounds);

  // T needs `void Compute(const StagePoint&)`. See SharedValues.
  template <typename T>
  Shared<T> Share(T value) {
    shared_.slots.push_back(
        std::make_unique<SharedValues::TypedSlot<T>>(std::move(value)));
    return Shared<T>(static_cast<Index>(shared_.slots.size()) - 1);
  }

  std::unique_ptr<Stage> Build() const;

 private:
  struct NamedTerm {
    std::string name;
    Term term;
  };
  struct ResidualTerm {
    std::string name;
    Term term;
    Loss loss;
  };
  struct ConstraintTerm {
    std::string name;
    Term term;
    Bounds bounds;
    std::optional<Penalty> soft;
  };

  std::shared_ptr<const Manifold> state_;
  std::shared_ptr<const Manifold> next_state_;
  Index num_controls_;
  Index num_parameters_;
  Term dynamics_;
  bool has_dynamics_ = false;
  std::vector<ResidualTerm> residuals_;
  std::vector<NamedTerm> costs_;
  std::vector<ConstraintTerm> constraints_;
  Bounds state_bounds_;
  Bounds control_bounds_;
  SharedValues shared_;
};

}  // namespace slop
