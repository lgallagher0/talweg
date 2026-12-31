# Internals

How the parts of the solver fit together. The headers named here are the contract; this page is the map. How to use the library is in [problems.md](problems.md) and [methods.md](methods.md).

## The parts at a glance

![The parts of the solver and what each uses. The text below and the table name them.](pictures/parts.svg)

Purple is what you write. Green parts are chosen by the config, one class for each choice. Grey parts are the same for every algorithm. An arrow means "uses".

- **All green parts share one `SolverState`,** which holds the current and trial `Point` and the `Step` between them. They never call each other except as drawn.
- **A new algorithm is usually one new green class.** Interior point and augmented Lagrangian differ mainly in their `ConstraintHandler`.

## Who owns what

| Seam | Header | Job |
| --- | --- | --- |
| `StoredMatrix` | `core/stored_matrix.h` | A Jacobian or Hessian. User code writes it, and linear solvers read the same memory. |
| `ProblemInfo` | `problem/problem_info.h` | The problem as algorithms see it: one general NLP, whatever class the user wrote |
| `Evaluator` | `problem/evaluator.h` | The only caller of user code. Caching, counting, timing, scaling, finite differences. Owns the derivatives. |
| `KktSystem`, `KktSolver` | `linalg/kkt.h` | The one linear system, and everything that solves it |
| `QpProblem`, `QpBackend` | `qp/qp_backend.h` | A QP or LP with hard and soft L1 rows, and everything that solves it. `NonconvexQp` accepts an indefinite Hessian; DAQP, PIQP and HiGHS sit behind it |
| `Iterate`, `Step`, `Measures` | `solver/iterate.h` | Variables, slacks, multipliers and their changes; `phi` and `theta` |
| `ConstraintHandler` | `solver/constraint_handler.h` | One method's terms: barrier, augmented Lagrangian, restoration |
| `Formulation` | `solver/formulation.h` | The inner problem: the original one plus the sum of its handlers' terms |
| `HessianModel`, `StepSolver`, `StepApplier`, `StepMechanism`, `StepAcceptance`, `RelaxationMethod` | `solver/strategies.h` | One per row of the config, sharing one `SolverState` |

Each family has a directory under `algorithms/` with its own `presets.cc`, a header of `Make...` functions that the solver calls, and a `rules.cc` if some of its settings need checking.

## Conventions

- **Signs.** `L = f + lambda' c + (z_upper - z_lower)' x`. A multiplier is positive when an upper bound is active. The parts `z_lower` and `z_upper` are never negative.
- **Rows** are equations `r = c - slack - above + below = 0`. The slack is the value that `c` is compared with: a barrier's variable, a projection onto the bounds, or the bound of an equality.
- **Points and steps.** `x` holds points. Everything else about variables, bounds included, is indexed by step coordinate. `point_of_step[j]` finds the entry of `x` that a bound applies to.
- **Order in a control problem.** Variables `x_0, u_0, x_1, ..., x_N, u_N, parameters`. Rows: initial, then each stage's dynamics and its constraints. Dynamics rows are `f(x_k, u_k) - x_{k+1}`.
- **Matrices** start at zero and are never cleared between user calls. Symmetric ones store the lower triangle. Entries listed twice are summed.
- **Linear solves return changes,** `dx` and `dlambda`, not new multipliers.
- **Nothing disappears.** A fixed variable is *pinned*: the linear solver is given its step. A switched-off row is *inactive*: the solver is given its multiplier. Sizes and patterns never change.
- **`dual_regularization` is a crutch, `diagonal` is not.** Refinement removes the first. Barrier terms, Hessian shift and LM damping go in the second and stay.
- **Threads.** The solver owns one `ThreadPool` (`core/thread_pool.h`) if `threads` is above 1, and lends it to the evaluator. Use the same one for any other loop, with a `LoopWork` for each. The body of index `i` may write only what belongs to `i`.
- **Memory.** Allocate at setup. No virtual calls per matrix element.
- **Scaling** happens in the evaluator. Only the convergence test and the results undo it.

## Starting a solve

1. `Evaluator::StartSolve`. If the config scales, evaluate derivatives at the guess and call `SetScaling`.
2. `AssignTreatments`, the handlers and the `Formulation`. They depend on the scaling, so they come after it. Keep them between solves if it does not change.
3. `Formulation::PreparePoint` moves `x` inside its bounds. `EvaluateValues`. `Formulation::Initialize` sets slacks, multipliers, `mu` and `rho`. After the first derivatives, `Formulation::ChooseParameters` may derive `rho` from them.
4. `EvaluateDerivatives`. Estimate `lambda` if it is unknown, with a null Hessian and a unit `diagonal`. `Measure`.
5. `StepAcceptance::Reset` and `RunLoop`.

Handlers run in a fixed order: the barrier, then the augmented Lagrangian, which needs the step of a barrier's slack.

## One iteration

The loop is the same for every algorithm. `current` always has values, measures and derivatives.

```
gradient of the Lagrangian; residuals of the original problem; observers; done?
while Formulation::Update(...)            next mu, rho or multiplier estimate
    UpdateSlacks, Measure, StepAcceptance::Reset
StepSolver::Prepare                       evaluates the Hessian
StepMechanism::Advance                    leaves the next point in state.trial
    EvaluateTrialDerivatives              once it passes, before Accept. Calls
                                          HessianModel::BeforeMove first
    kNoStep or kInfeasible:  RelaxationMethod::Run, which also fills state.trial
Formulation::StepAccepted, Measure       a barrier may move bounds by roundoff
Evaluator::StepAccepted; swap current and trial
HessianModel::AfterMove
```

`Update` returns true at most a few times in a row; a handler must not loop forever.

**`KktStepSolver` may build its system several times per step.** An inequality in the augmented Lagrangian is a term with a kink, and a full step can cross it. `Formulation::PlanActiveSet` asks each handler which side the step ends on. If that changed, the system is built and factored again for that side, up to five times. This costs factorizations but no evaluations. Without it, nonconvex problems needed 10 to 34 trial points per step near a solution.

**Corrections cover augmented Lagrangian rows.** Where constraints curve, a step along them leaves them by about its size squared, and a large `rho` makes that expensive. `StepSolver::Correct` solves again with the same matrix and the rows' values at the trial point.

Two strategies fill in the middle:

| | KKT step: interior point, augmented Lagrangian, LM, DDP | QP step: SQP, SLP |
| --- | --- | --- |
| `Prepare` | `BuildKkt` for the system and right-hand side, `HessianWeights`, `HessianModel::Evaluate` | `HessianModel::Evaluate`, then convexify. `H` is positive definite if `KktSolver` returns `kOk` with every row inactive. |
| `Compute(radius, damping)` | Add damping times `gauss_newton_diagonal`. `Factor`; raise the shift on `kWrongInertia`, set `dual_regularization` on `kSingular`. `Solve`. | Bounds `[lower - x, upper - x]` cut to the radius, rows `[row_lower - c, row_upper - c]`. `QpBackend::Solve`. Then `dlambda = y - lambda`. Drop multipliers of the radius. |
| Both | `Formulation::CompleteStep` fills in the other variables, the step limits and the model | The same, then set `dz` from the QP |
| `Correct(rows)` | New right-hand side, same factors | Same QP with `c` replaced by `rows`, in `kPenalized` rows too |
| Typical `Advance` | Line search: `Compute` once, then `EvaluateTrial` and `Test` with shorter steps. LM: `Compute` again with more damping. | Trust region: `Compute` again with a smaller radius |
| Infeasible | Never reported: contradicting rows show up as steps that acceptance rejects | `QpStatus::kInfeasible` |

- **A trust region takes tiny steps,** at the level of roundoff in `x`, without a test, at most five in a row. They can still correct the multipliers.
- **A gap can vanish in roundoff** when a problem has no interior. The barrier then moves its own copy of that bound, by at most about 2e-12 relative to its size. If the multiplier exceeds 1e10 first, it moves the bound by up to 1% of the primal tolerance. Convergence is judged with the original bounds.
- **Every trial is reported** through `ReportTrial`, once, by the mechanism that tested it.
- **Acceptance sees two numbers:** `phi`, the smooth part, and `theta`, the sum of `|r|` over exact rows. A merit function compares `phi + nu * theta`; a filter compares them separately. With only augmented Lagrangian rows, `theta` is 0.
- **A rollout** is a `StepApplier`. It gets the step, asks `Step::kkt_solver` for its `gains()`, and calls `PredictNextState` stage by stage. Everything else is unchanged.
- **Restoration** builds a second `SolverState` with its own `Formulation`, acceptance and mechanism, the same evaluator and KKT solver, and calls `RunLoop` with its own stopping condition. Its handlers give the objective weight 0 and make the rows elastic. For SQP, the rows become `kPenalized` instead, so `phi` is the violation. Both first try with dynamics and initial rows still hard.
- **Infeasibility.** Restoration proves it for methods that have one. For the others, `Solver::Impl::ShowInfeasible` looks at the closest point inside the bounds once the violation stalls. Without penalties, or when a penalty is at its limit, it first moves on to the least violation nearby, keeping the given initial state. The claim needs a stationary point with no direction of negative curvature.
  - **A stalled violation starts restoration.** Line searches can accept tiny steps at the least violation for ever, and restoration alone starts only when one fails. So `ShowInfeasible` also looks there, without moving, and sets `SolverState::start_relaxation`. If restoration then finds nothing, the method goes on.
  - **For a relaxation, the search ends early:** once the violation is 10% lower, the method has not stalled at a minimum. Other methods search in full, since they may never end by themselves: `Ddp` then took 3,000 iterations instead of 82 on a car whose goal is inside an obstacle.
  - **A relaxation's point has to be a minimum too.** It knows only that the point is stationary for the sum of violations, which a maximum is as well. `InfeasibilityTest` looks at the curvature of their squares, and searches from there if that does not decide it.
  - **Before the verdict, every method searches from the user's guess,** without the objective, and starts again, once, if that finds a feasible point. After that, a failure is `kNumericalFailure`, since a feasible point is known. The claim is still local.
- **QP solves stop at the time limit.** `QpProblem::deadline` reaches every backend, and each returns `kTimeLimit` soon after it, at the latest when its current factorization ends.
- **The equality step of SQP** is an active-set method with the exact Hessian (`qp/active_set.h`) that starts from the convex QP's solution and goes on until the exact QP is solved. For small problems, `NonconvexQp` does this with dense matrices, and also follows negative curvature to the next constraint. For larger ones, `KktEqualityStep` does it with the solver's `KktSolver`: active bounds are pinned, and inactive rows get their multiplier as the right-hand side. If the inertia is wrong, it follows a direction of a shifted system down to the next bounds, several at a time.
- **QP steps from feasible points always go downhill.** An indefinite QP can have a local solution that is worse than no step. `NonconvexQp` then searches again from zero.
- **L-BFGS** gives a `HessianView` with a multiple of the identity and a `low_rank` term, and no matrix. `WithLowRank` makes any solver accept that. `QuasiNewton` keeps its own matrix and copies it into the evaluator's Hessian. In a control problem each stage learns from its own rows and controls. The parameters' share of the cost gradient cannot be told apart by stage, so it is split evenly.

## Riccati

A Riccati solver is a `KktSolver` that reads `stage(k)`, `next_state(k)` and `initial()` instead of the whole matrix. Row kinds decide the treatment: `kExact` rows are eliminated, `kRegularized` rows are folded into the Hessian, and inactive rows are skipped. Pinned variables become exact rows of their stage. Refinement, and right-hand sides of pinned and inactive entries, are in the base class.

Two things to keep in mind there. `StoredMatrix` remembers which `next_state(k)` blocks are diagonal, so that products and Riccati skip their zeros; asking for writing access forgets it, so read through a `const` reference. And the order of rows decides which of several contradictory ones is dropped: a kernel that reorders them can turn `infeasible` into an endless solve.

## Where the time goes

`tools/tw profile <target> [args]` samples a release program once per millisecond and writes a flamegraph. `--below '^Solver::Solve'` leaves out the rest of the program. These shares, in percent, are from 3,000 to 6,000 samples each on an Apple silicon Mac that was also doing other work. The names are those of the benchmarks: Go2 is a robot with four legs, G1 a humanoid, `arm7` an arm with seven joints; `hs100` and `large_corkscrw` come from CUTEst. The solver is `InteriorPoint` unless another one is named, and `LevenbergMarquardt` for the last two.

| Work | Functions | Around them | Assembly | Factor | Solve, refine | Line search or trust region | Setup | Else |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `quadrotor3d_obstacles` | 11 | 19 | 3 | 31 | 19 | 4 | 1 | 13 |
| `go2_trot` | 19 | 10 | 2 | 45 | 17 | 1 | 0 | 6 |
| `g1_step` | 31 | 9 | 2 | 35 | 16 | 1 | 0 | 7 |
| `arm7_t00` | 77 | 6 | 2 | 6 | 4 | 2 | 1 | 3 |
| `pendulum_n2000` | 17 | 36 | 3 | 6 | 22 | 5 | 4 | 7 |
| `go2_trot`, `ProximalAl` | 14 | 12 | 3 | 46 | 18 | 1 | 0 | 5 |
| `arm7_t00`, `FilterSqp` | 3 | 0 | 0 | 51 | 33 | 13 | 0 | 0 |
| `mpc_go2`, all but the first warm | 23 | 12 | 2 | 44 | 10 | 1 | 1 | 8 |
| `hs100`, repeated | 29 | 7 | 3 | 19 | 15 | 6 | 9 | 14 |
| `large_corkscrw`, sparse | 12 | 1 | 1 | 59 | 21 | 1 | 0 | 5 |
| Power grid, 1354 buses | 1 | 1 | 1 | 67 | 23 | 3 | 0 | 5 |
| Bundle on a street, 100 cameras | 21 | 40 | 0 | 25 | 10 | 0 | 3 | 1 |
| Robust pose graph, 2000 poses in 3D | 7 | 12 | 0 | 74 | 5 | 0 | 1 | 0 |

"Around them" is what the evaluator and the benchmark's stages do besides calling the functions: copies, scaling, and products of residual Jacobians, which are half of it for bundles. The QPs of `FilterSqp` count as factorization and solves.

**What is dear and stays:**

- **Factorization.** On sparse problems it is MUMPS. On robots with contacts it is spread over many Riccati kernels, the largest 8% in `go2_trot`. On the quadrotor one kernel of fixed size takes 18%.
- **At least one residual per solve,** 3 to 7% of a control solve. It is how we know that a step is accurate.
- **One extra MUMPS solve per factorization,** 4 to 9%, looks for tiny pivots. Without it the inertia can be wrong.
- **`J' lambda` is computed twice per iteration,** for the stationarity test and for the right-hand side, up to 1.5% each. Reusing the first would change the last digits.
- **Reading the clock,** about 5% on problems as small as `hs100`. Nothing on others.
- **Setup** is at most 4%, except for tiny problems.

## Why it is not done otherwise

Numbers are counts on our tuning problems: 223 small ones from CUTEst and 65 control
problems, unless stated.

### Problems

- **Collocation with the states inside an interval as variables** made Riccati 8, 12 and
  17 times slower with 4, 12 and 24 states. `Phase` computes those states instead.
- **States on manifolds in `Phase` and `Integrate`** need derivatives of `x (+) dx` at the
  `dx` of the step. `Manifold` has them only at `dx = 0`.
- **Variables are not scaled automatically.** Newton steps do not depend on their units.
  Only the trust region and the Hessian shift do, and `UserScaling` sets those.
- **There is no special treatment of complementarity.** It would need its own kind of
  constraint, which knows that one of two nonnegative values is zero, and a test for
  stationary points that are no KKT points.

### Interior point

- **Bounds are not relaxed, as IPOPT does.** Relaxing them by 1e-8 took IPOPT from 215 to
  200 small problems under our test, because large multipliers turn 1e-8 into a
  complementarity error above 1e-6.
- **`mu` does not follow LOQO's adaptive rule.** It lost 2 to 5 problems under every
  setting tried and saved nothing.
- **A large error at a warm start does not raise `mu`.** The new initial state causes most
  of it, and one step removes that. Deriving `mu` from the error took 8 to 21 iterations
  on the recorded arm instead of 6.
- **There is no watchdog,** which takes some full steps untested. It solved nothing new
  and saved at most 1.2% of the iterations.
- **Restoration keeps exact Hessians.** With Gauss-Newton, a pendulum with a goal out of reach stopped
  after 1,011 iterations instead of 31, away from the least violation.

### Augmented Lagrangian, Levenberg-Marquardt and DDP

- **There is no pure quadratic penalty.** In place of the augmented Lagrangian it lost 24
  small and 4 control problems and won one.
- **Multipliers do not change within an inner problem.** Updating them whenever the error
  halved solved 71 instead of 76 of 90 control problems.
- **Warm starts do not carry penalties over.** Solves only raise them, so along a sequence
  they rose to 1e8.
- **Acceptance is monotone.** Comparing with the worst of the last five points cost
  `ProximalAl` 20% more iterations.
- **The penalty of a control problem starts at 10,** although some problems want 1e4. No
  higher start and no rule that reads it off the first steps solved as many.
- **Damping leaves the constraints out.** Otherwise a higher penalty would also raise the
  damping and choke steps along the constraints.
- **Control bounds are not handled inside the backward pass,** as in box-DDP. That needs a
  small QP in every stage, and has not been tried.

### SQP

- **DAQP comes first for small problems.** With PIQP first, as many were solved, in 16 s
  instead of 9.
- **OSQP and ProxQP are not used.** Of 101 recorded QPs without stages, PIQP solved 80 at
  1e-9 and 97 at 1e-3, OSQP 64 at 1e-3 and ProxQP 46 at 1e-9. The Cholesky ordering in our
  build of ProxQP may be at fault.
- **HPIPM is not linked.** On recorded control QPs it takes about as long as `InteriorQp`,
  solved fewer at 1e-9 with our settings, and does not say when a QP is infeasible.
- **`InteriorQp` starts cold.** From the last solution it took 20 iterations instead of 11.
- **All QPs get the same tolerance.** Looser ones far from the solution lost problems.
- **With stages the equality step ends after 3 factorizations.** Up to 50 took 68% of the
  time on `mpc_go2` and solved fewer runs. Without stages the limit stays 50, since every
  lower one loses `CAMSHAPE` from CUTEst, the shape of a cam.

### Linear algebra

- **Riccati is ours** because one recursion has to take exact, penalized and barrier rows
  and parameters that all stages share.
- **QDLDL is only a Cholesky.** It does not pivot, so as an LDL it needed regularization,
  refinement and a fallback, and no problem was better for it.
- **MUMPS orders with QAMD.** AMD saves up to 60% of the operations on large power grids,
  but one dense row makes the ordering itself quadratic.
- **The pivot threshold of MUMPS is 1e-4.** At 1e-6, the default of IPOPT, the inertia was
  sometimes wrong, which refinement cannot notice.
- **Ceres is not an inner solver.** Penalties, multipliers and damping change between
  steps, and the loop has to work with Riccati and exact constraints too.

## Testing

- `MakeReferenceKktSolver()` accepts every layout and every kind of row. Compare any linear solver with it.
- `solver/formulation_test.cc` runs complete small methods through these interfaces, and shows how a handler is written.
- `solver/allocation_test.cc` shows how to forbid allocation in iterations.
- `TraceRecorder` writes a CSV row per iteration, and `run_talweg ... trace=<path>` uses it. `SubproblemView::Write` saves a KKT system or QP, and `ReadSubproblem` loads it.
- `problem/test_problems_test_util.h` has small problems with known solutions.
