# Methods

[Two tables](../README.md#methods) say which preset to start with. This page explains
what the presets consist of, how to change one, how to start from an earlier solution,
and when a solve ends.

## A method from parts

`SolverConfig` has one field per choice, and each choice has settings of its own.
[config.h](../talweg/solver/config.h) documents all of them.

| Field | Question | Choices |
| --- | --- | --- |
| `curvature` | How is the Hessian formed? | `ExactHessian`, `GaussNewton`, `QuasiNewton`, `LBfgs`, `ZeroCurvature` |
| `equalities`, `dynamics` | How are equations enforced? | `Exact`, `AugmentedLagrangian` |
| `inequalities` | How are ranges and bounds enforced? | `Barrier`, `AugmentedLagrangian`, or `Exact` with a QP or LP solver |
| `subproblem` | What computes the step? | `Auto`, `Riccati`, `Ldl`, `Cholesky`, `QpSolver`, `LpSolver` |
| `mechanism` | How is a bad step shortened? | `LineSearch`, `TrustRegion`, `LevenbergMarquardt` |
| `acceptance` | When is a step good enough? | `MeritFunction`, `Filter`, `Funnel` |
| `relaxation` | What if no step is? | `NoRelaxation`, `Restoration`, `Elastic` |
| `step` | How is it applied? | `LinearStep`, or `NonlinearRollout`, which simulates the dynamics |
| `convexification` | What if the curvature is indefinite? | `Shift`, `NoConvexification` |
| `scaling` | In which units? | `NoScaling`, `GradientScaling`, `UserScaling` |

A preset returns a config, which can be edited before `Solver::Create`:

```cpp
auto config = talweg::presets::InteriorPoint();
config.inequalities = talweg::Barrier{.mu0 = 0.1};
config.tolerances.primal = 1e-8;
```

Assigning a part sets its other settings to the defaults in config.h. Those are the
values of `InteriorPoint`, also where another preset has its own: to change one setting of
the filter of `FilterSqp`, use `std::get<talweg::Filter>(config.acceptance)`.

In the same way `Ddp` becomes iLQR with `config.curvature = GaussNewton{}`, FDDP with
`config.step = NonlinearRollout{.close_gaps_gradually = true}`, and interior-point DDP
with `config.inequalities = Barrier{}`.

Not every combination works. A barrier needs an interior, so it cannot enforce an
equation; a rollout needs the feedback gains of Riccati; exact inequalities need a QP or
LP solver. `Solver::Create` returns all conflicts in one error, and `CheckConfig` returns
them as a list. A combination that passes but is no preset is allowed; those are tested
on ten small problems only.

`ToText(config)` and `ConfigFromText(text)` save and load a config. `result.config` is
the one that ran, with every automatic choice filled in.

Two presets are not in those tables. `Newton` is a line search with exact Hessians, for
problems without inequalities or bounds; it is the simplest preset and a baseline.
`FunnelSqp` is `FilterSqp` with a funnel in place of the filter: it accepts a step by one
limit on the violation, which shrinks, instead of a list of earlier points.

## The step

Except for SQP and SLP, every method computes its steps from one kind of linear system:

```math
\begin{pmatrix} H & J^\top \\ J & -D \end{pmatrix}
\begin{pmatrix} \Delta x \\ \Delta \lambda \end{pmatrix}
= -\begin{pmatrix} g + J^\top \lambda \\ r \end{pmatrix}
```

`H` is the Hessian of the Lagrangian or an approximation, `J` the Jacobian of the
constraints, `g` the gradient of the objective with its barrier terms, `lambda` the
multipliers and `r` the residuals of the constraints. How a constraint is enforced
decides its entry in the diagonal matrix `D`, and with it what `r` means:

| Enforced by | Entry of `D` |
| --- | --- |
| `Exact` | 0 |
| `AugmentedLagrangian` with penalty `rho` | `1 / rho` |
| `Barrier` with slack `s` and multiplier `z` | `s / z` |

This is why the choices can be combined, and why one Riccati recursion serves all of
them. Its time is proportional to the number of stages and to the cube of the number of
states and controls in each.

One factorization per step is usual. More follow if the matrix has the wrong inertia, if
`LevenbergMarquardt` raises the damping, or if the step switches a penalized inequality on
or off.

The SQP methods linearize the constraints and solve a QP, which finds the active ones at
the price of several factorizations per step. `FilterSqp` uses DAQP for small problems,
an interior-point method around Riccati for problems with stages, and PIQP for other
large ones. The last two start every QP from scratch.

A merit function adds up what each kind of constraint contributes:

```math
\varphi(x) = f(x) - \mu \sum_i \log s_i
+ \sum_i \frac{\rho_i}{2} \, \mathrm{dist}\Big(c_i(x) + \frac{\lambda_i}{\rho_i},\, [c_{lb,i},\, c_{ub,i}]\Big)^2
+ \nu \sum_i |r_i|
```

The sums run over barrier terms, penalized constraints and exact ones, and
`dist` is the distance to the interval. The parameters `mu` and `rho` change
only between inner problems. `Filter` compares the last sum with the rest separately,
so it needs no weight `nu`.

## Exact Hessians or Gauss-Newton

`InteriorPoint`, `FilterSqp`, `ProximalAl` and `Ddp` use the second derivatives of
constraints and dynamics, which `Autodiff` supplies. Near a solution they converge
faster with them. Far from one, `H` can be indefinite, and the step then costs extra
factorizations or falls back to Gauss-Newton.

`GaussNewton` leaves those derivatives out. An iteration is cheaper, and that is often
enough for a sum of squares that is small at the solution. Without residuals in the cost
it has little curvature to go by.

`LevenbergMarquardt` uses Gauss-Newton. If its constraints are curved and supply second
derivatives, try `config.curvature = ExactHessian{.residuals = false}`.

## Warm starts and model predictive control

A `Trajectory` with multipliers, such as `result.solution`, is a warm start. The solver
takes over the variables, the multipliers and the barrier parameter, but no penalties.
[mpc.cc](../examples/mpc.cc) is a complete loop. If stages differ or have targets of
their own, update them too:

```cpp
solver.SetInitialState(measured_state).IgnoreError();
solver.stage<ArmStage>(k).set_target(Eigen::Vector2d::Zero());
solver.ShiftHorizon().IgnoreError();
talweg::Solver::ShiftHorizon(&previous.solution);
return solver.Solve(previous.solution);
```

`ArmStage` is a stage class of your own with a setter. Setters may change numbers, but
not sizes, sparsity or which bounds are finite. `solver.ShiftHorizon()` moves every stage
object one step earlier; an overload takes new stages for the end.

`solver.Solve(guess, &result)` reuses the memory of `result`. From the second call on,
`InteriorPoint` and `Ddp` allocate nothing on an `OcpProblem`.

If the time per sample is limited:

- `SetLimits(max_iterations, max_seconds)` ends a solve early, with the status
  `kMaxIterations` or `kTimeLimit`. The next solve goes on from there. The solver checks
  the time between evaluations, so one of them can overrun the limit.
- `Feedback(result, k, state, control)` gives `u_k + K_k (x - x_k)` inside the bounds of
  the control. A controller can solve for the predicted state before the sample and
  correct the control once the state is measured.
- With `FilterSqp` and only one to three iterations per sample, set
  `ExactHessian{.fall_back = HessianFallback::kGaussNewton}`.

Give constraints a margin. A plan that touches an obstacle is pushed into it by the next
disturbance.

## When a solve ends

All methods use the same test, on the problem as you stated it:

| Tolerance, `1e-6` by default | Compared with |
| --- | --- |
| `primal` | The largest violation of a constraint, bound or equation of the dynamics |
| `dual` | The largest entry of the gradient of the Lagrangian, divided by `s` |
| `complementarity` | The largest product of a multiplier and its distance to the bound, divided by `s` |

As in IPOPT, `s` is the mean size of the multipliers divided by 100, and at least 1.
`dual_cap` and `complementarity_cap` limit the undivided values, so that large
multipliers cannot hide a bad answer. Without constraints, `LevenbergMarquardt` also
converges where the gradient is only roundoff.

| `result.status` | Meaning |
| --- | --- |
| `kConverged` | All tests pass |
| `kAcceptable` | Progress stalled or the solve ended early, and the tests pass with tolerances 100 times as large |
| `kLocallyInfeasible` | No small step reduces the violation. There may be a feasible point elsewhere |
| `kUnbounded` | The objective falls without limit at feasible points |
| `kMaxIterations`, `kTimeLimit`, `kStopped` | A limit was reached, or an observer stopped the solve |
| `kNumericalFailure` | `result.message` says why |

`result.residuals` has the three values. `result.stats` counts evaluations and
factorizations and splits the time between your functions and the solver.

## Observers

`ProgressPrinter` prints a line per iteration, and `TraceRecorder` writes the same
numbers to a CSV file. An observer of your own sees every iterate:

```cpp
class LargestVariable : public talweg::Observer {
 public:
  talweg::Action OnIteration(const talweg::IterationView& view) override {
    std::printf("%4d  %10.3e\n", view.iteration,
                view.x->lpNorm<Eigen::Infinity>());
    return talweg::Action::kContinue;
  }
};
```

`kStop` ends the solve. The solver waits for each callback. An observer can also ask for
every trial point, or for every linear system and QP and save those to a file.

## If a solve fails

1. Run `CheckDerivatives` at a point where few entries are zero.
2. Read `result.message` and the output of `ProgressPrinter`.
3. Try another guess. All methods are local, and the violation of the constraints can
   have a local minimum too.
4. Try a method that enforces constraints in another way. A robot arm had to move between
   two shelves, and the guess was to stand still: `ProximalAl` and `Ddp` solved all 8
   perturbed starts, `InteriorPoint`, `FilterSqp` and IPOPT none.
5. Bring variables and constraints to sizes near 1, or state their sizes in
   `UserScaling`.

## Where the methods come from

| Part | Source |
| --- | --- |
| Methods as combinations of parts | Vanaret and Leyffer, [2026](https://doi.org/10.1007/s12532-026-00310-9) |
| `InteriorPoint` | Wächter and Biegler, [2006](https://doi.org/10.1007/s10107-004-0559-y) |
| Riccati recursion with exact equations in the stages | Vanroye, De Schutter and Decré, [2023](https://doi.org/10.1002/oca.3064) |
| `FilterSqp` | Fletcher and Leyffer, [2002](https://doi.org/10.1007/s101070100244) |
| `Funnel` | Kiessling, Leyffer and Vanaret, [2025](https://doi.org/10.1007/s10107-025-02284-3) |
| `Slqp` | Byrd, Gould, Nocedal and Waltz, [2003](https://doi.org/10.1007/s10107-003-0485-4) |
| Augmented Lagrangian of equations | Hestenes, [1969](https://doi.org/10.1007/BF00927673) |
| Augmented Lagrangian of ranges and bounds | Rockafellar, [1973](https://doi.org/10.1007/BF00934777) |
| Its primal-dual form | Gill and Robinson, [2010](https://doi.org/10.1007/s10589-010-9339-1) |
| `ProximalAl` | Jallet and others, [2025](https://doi.org/10.1109/TRO.2025.3554437) |
| `LevenbergMarquardt` | Levenberg, [1944](https://doi.org/10.1090/qam/10666), and Marquardt, [1963](https://doi.org/10.1137/0111030) |
| Elimination of points in bundle adjustment | Triggs and others, [2000](https://doi.org/10.1007/3-540-44480-7_21) |
| `Ddp` | Mayne, [1966](https://doi.org/10.1080/00207176608921369) |
| iLQR | Li and Todorov, [2004](https://doi.org/10.5220/0001143902220229) |
| FDDP | Mastalli and others, [2020](https://doi.org/10.1109/ICRA40945.2020.9196673) |
| Few iterations per sample | Diehl, Bock and Schlöder, [2005](https://doi.org/10.1137/S0363012902400713) |
| Solving ahead, then `Feedback` | Zavala and Biegler, [2009](https://doi.org/10.1016/j.automatica.2008.06.011) |

The QP and linear solvers of others are named in the [license section](../README.md#license).
