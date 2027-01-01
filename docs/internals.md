# How a solve works

`Solver::Create` takes ownership of a problem, validates its dimensions and
configuration, and allocates the workspace. `Solve` reuses that workspace
for subsequent guesses. Start with [solver.h](../slop/solver/solver.h) for
the public API and [solver.cc](../slop/solver/solver.cc) for the control flow.

![Dependencies between the problem, solver strategies, state and linear algebra modules](pictures/parts.svg)

The diagram uses purple for application code, green for components selected
by the configuration and gray for shared infrastructure. Arrows point to
the components a caller uses.

## Model and memory layout

[`ProblemInfo`](../slop/problem/problem_info.h) records dimensions, bounds,
constraint groups and the matrix layout. Algorithms can work with a general
nonlinear program or a trajectory through the same interface.

| Layout | Structure available to the solver |
| --- | --- |
| `DenseLayout` | Every matrix entry has storage. |
| `SparseLayout` | The model supplies fixed patterns for the derivative matrices. |
| `OcpLayout` | Stage sizes identify local variables, neighboring dynamics and shared parameters. |

[`StoredMatrix`](../slop/core/stored_matrix.h) owns derivative storage.
[`Evaluator`](../slop/problem/evaluator.h) calls the model, caches results,
applies scaling and counts evaluations. The linear solver reads the resulting
matrices in their existing layout.

Bounds are read again at the start of each solve. Some of the setup depends on
which of them are finite or equal. When that changes, the solver builds its
strategies again, as `Create` does, and keeps the evaluator and the analysis
of the linear system.

### Coordinates and multiplier signs

A [trajectory](../slop/problem/trajectory.h) stores points in `x`, constraint
multipliers in `lambda` and bound multipliers in `z`. A point and its step
can have different sizes. For instance, four quaternion coefficients require
three tangent coordinates. Index derivatives and increments by step coordinate.

The Lagrangian convention is `L = f + λᵀc + zᵀx`. An active upper bound has
a positive multiplier. An active lower bound has a negative one. In Euclidean
coordinates, the initial residual is `x₀ − initial_state` and each dynamics
residual is `F(xₖ, uₖ) − xₖ₊₁`. For other states use the manifold's difference
operation. These signs matter when importing multipliers or checking a warm start.

Only the tangent coordinates in `initial_fixed()` contribute
initial rows, in sorted order. A fully free start has zero initial rows.
The trajectory distinguishes `FreeInitialState()` from a list naming every
current coordinate. Only the former frees new coordinates when shifting to
a larger state.

### Continuous-time states

For a step starting at $b$, [the integrator](../slop/problem/manifold_interval.cc)
uses $d = \operatorname{Difference}(b,x)$ with initial value zero. Write $A$
and $B$ for the Jacobians of the difference with respect to $b$ and $x$.
The local rate is $B f(x,u)$, where $x = \operatorname{Integrate}(b,d)$.
The same Runge–Kutta methods apply to this equation as to a Euclidean state.

In a Euclidean part of the state, moving the base point has the same effect as
moving the initial value of $d$. The local solve therefore tracks the dependence
on the base point separately only for the other parts, which
`Manifold::ForEachPart` lists. At the end of a step, and at each point that
Radau's method solves for, solve $B \delta x = \delta d - A \delta b$ to recover
the state Jacobian. Start a new chart at the next step.

## One iteration

1. The evaluator computes values and derivatives at the current point.
   [`SolverState`](../slop/solver/strategies.h) holds the accepted point,
   trial point and proposed step.
2. [`Formulation`](../slop/solver/formulation.h) combines the model with
   contributions from [constraint handlers](../slop/solver/constraint_handler.h).
   A barrier contributes slack terms. An augmented Lagrangian contributes
   multiplier and penalty terms. A soft L2 constraint is such a penalty term
   with a fixed weight, also in methods with a barrier.
3. `HessianModel` supplies curvature. `StepSolver` solves either a
   [KKT system](../slop/linalg/kkt.h) or a
   [quadratic or linear program](../slop/qp/qp_backend.h).
4. `StepApplier` constructs the trial point. For DDP it runs the nonlinear
   dynamics forward with feedback. A rollout can only hold the first state
   exactly, so `Ddp` treats equal bounds on later states as constraints of
   the augmented Lagrangian.
   `StepAcceptance` evaluates progress in cost and feasibility.
5. `StepMechanism` controls retries, such as shortening the step or shrinking
   a trust region. If the main step cannot make progress, a configured
   restoration procedure can search for a point with lower constraint error.
   It ignores soft constraints, whose violation is part of the objective.
6. The solver updates the accepted iterate and reports progress to observers.
   The [stopping tests](methods.md#when-a-solve-ends) use the original
   problem's residuals. A final [`SolveResult`](../slop/solver/results.h)
   contains the trajectory, status, effective settings and work counters.

## Riccati recursion

The dynamics at stage *k* depend on the current state and control, and
constrain the next state. The [Riccati solver](../slop/riccati) uses this
ordering to eliminate variables backward from the terminal stage. At each
stage it computes how the control step depends on the state step. The backward
pass leaves the first state and shared parameters for a final small system.
Freeing the first state removes initial equations from that system and
leaves the stage recursion intact. A forward pass recovers the trajectory.
For fixed stage dimensions, the work grows linearly with the number of stages.
If exact rows or pinned states need controls so large that roundoff makes the
inertia look wrong or the solution inaccurate, the solver factors again with a
small regularization on them. Iterative refinement removes its effect.

A Riccati solve can also return feedback gains. Each matrix has one row per
control and one column per state step coordinate. Inspect `result.gains`
before relying on them, since other linear solvers leave this collection empty.
With a quasi-Newton Hessian they are the gains of that approximation, which can
be far from the exact ones.
After a step with a barrier, they are the gains of the barrier problem. These
are close to the exact ones only if the tolerances are small for the units of
the cost. In all other cases, and after a solve without a step, a bound or row
either holds in the gains or has no effect. It holds if its bounds are equal or
if it is active, unless it is a soft row that is violated at a constant price.
If more rows hold than later controls can satisfy from another state, some row
has to give way or become inactive there. The gains do not know which one, and
can be wrong.
A pinned state has a column like any other, because the state that a controller
measures need not equal the planned one.

### Control-limited sweep

With `NonlinearRollout::box_controls`, [BoxSweep](../slop/algorithms/ddp/box.cc)
builds each value Hessian and gradient together. The active set depends on
the gradient, so a linear KKT factorization cannot be reused for arbitrary
right-hand sides. The step solver still handles regularization, curvature
fallback and changes of AL activity. Each sweep counts as one factorization,
including failed attempts. The stage subproblems do not pass through the
generic QP backend or the linear subproblem observer.

The control step lies between the actuator limits minus the current control.
One input uses scalar projection, and two check the interior and the edges.
Larger blocks use projected Newton with a Cholesky factor of the free controls,
as in [Tassa et al.](https://roboti.us/lab/papers/TassaICRA14.pdf)
Each gradient component is tested against the roundoff in its dot product.
If projection spoils the predicted decrease, as where a stiff penalty couples the
controls, the step ends at the first bound and holds that control for the next
reduced solve.
Active controls have zero gain but their displacement enters the value
gradient. The sweep clamps the linear prediction, and the rollout corrects it
for nonlinear feedback. If a change of activity makes the direction uphill at a
dynamically feasible point, the solver retries with more regularization. This
local policy does not in general solve a whole horizon box QP in one sweep.

The augmented Lagrangian excludes these bounds. The solver recovers their
multipliers from the Lagrangian gradient at each accepted point and after
multiplier updates. Where the gradient would move a control off its bound into
the box, the multiplier is zero and the gradient counts in the dual residual.
As in ordinary DDP, the gains in the result are recomputed with the controls at
active bounds held fixed.

## Extending the solver

Look in [`slop/algorithms`](../slop/algorithms) for the preset and implementation
of each algorithm. To add a setting, update [the configuration](../slop/solver/config.h),
[the visitor](../slop/solver/config_visit.h) and the relevant validation rules.
Check [the Python bindings](../python/src) when exposing a new type.

Test a derivative against finite differences and a structured linear solve
against a small dense system. For a new algorithm, include a case with a
known solution and check the residuals as well as the objective. Use
`result.stats` to distinguish extra model evaluations from extra factorizations
or rejected steps. See [the development instructions](../AGENTS.md) for test
commands and [the benchmark guide](benchmarks.md) for comparisons.
