# Choosing a solver

Start with `InteriorPoint` for a constrained nonlinear program or trajectory,
and `LevenbergMarquardt` for a residual fit. Each preset returns a
`SolverConfig` that you can edit before calling `Solver.Create`.

```python
import slop

config = slop.presets.InteriorPoint()
config.max_iterations = 100
config.tolerances.primal = 1e-8
solver = slop.Solver.Create(problem, config)
result = solver.Solve(guess)
print(result.status, result.objective, result.stats.iterations)
```

Here `problem` is a built model and `guess` is a vector or a trajectory.
The same settings in C++ start with `auto config = slop::presets::InteriorPoint()`.
See the [preset declarations](../slop/solver/presets.h) and
[configuration fields](../slop/solver/config.h).

## Comparing presets in C++

The [swing-up example](../examples/swing_up.cc) defines a function
`Solve` that constructs the same pendulum model and initial guess on each
call. Replace its `main` with the following to compare two algorithms at
a tighter feasibility tolerance.

```cpp
int main() {
  slop::Tolerances tolerances;
  tolerances.primal = 1e-7;

  auto ip = slop::presets::InteriorPoint();
  auto sqp = slop::presets::FilterSqp();
  ip.tolerances = sqp.tolerances = tolerances;
  ip.max_iterations = sqp.max_iterations = 100;

  const bool ip_ok = Solve(ip);
  const bool sqp_ok = Solve(sqp);
  return ip_ok && sqp_ok ? 0 : 1;
}
```

Both runs test feasibility in the original units and use the same dual and
complementarity thresholds. To compare their cost per iteration, inspect
`result.stats.seconds` inside `Solve`. It separates time spent evaluating
the model, solving linear systems and solving quadratic programs.

## Presets

| Preset | When to use it | How it computes a step |
| --- | --- | --- |
| `InteriorPoint` | Bounds, nonlinear constraints or coupled stages | Uses a barrier for inequalities and a filter line search. |
| `LevenbergMarquardt` | Parameter estimation from residuals | Damps a Gauss–Newton step and updates multipliers for constraints. |
| `ProximalAl` | Problems where constraint curvature matters | Uses an augmented Lagrangian for constraints and dynamics. |
| `Ddp` | Control problems with a simulator | Applies feedback while integrating the nonlinear dynamics forward. |
| `FilterSqp` | Problems with active inequalities | Solves a quadratic program in a trust region. A filter compares cost and infeasibility. |
| `FunnelSqp` | SQP with an explicit limit on infeasibility | Tightens the permitted constraint error as the solve progresses. |
| `Slp` | Optima at a vertex of the feasible region | Solves linear programs with HiGHS. |
| `Slqp` | Problems where the active constraints identify a useful subspace | Uses HiGHS to select constraints and a quadratic step along them. That step uses dense matrices, so it suits small problems. |
| `Newton` | Unconstrained or equality-constrained models | Solves the Newton equations with a line search. Inequality bounds are unsupported. |

If equality constraints contradict each other by less than the tolerance, as
redundant ones with rounded limits can, use `InteriorPoint`: the SQP presets
fail there.

### Hessians

Choose `config.curvature` according to the derivatives you have and the
structure you want to preserve.

| Model | C++ setting | What the solver uses |
| --- | --- | --- |
| Exact Hessian | `slop::ExactHessian{}` | Second derivatives of the objective, constraints and dynamics, weighted by the current multipliers where applicable. |
| Gauss–Newton | `slop::GaussNewton{}` | Residual Jacobians and the Hessian of any scalar cost that supplies one. Omits second derivatives of residuals, constraints and dynamics. |
| BFGS | `slop::QuasiNewton{}` | A dense approximation of the Lagrangian Hessian, or one dense block per stage for optimal control. |
| L-BFGS | `slop::LBfgs{}` | A low-rank correction built from recent steps and gradient changes. The default history holds six pairs. |
| Zero curvature | `slop::ZeroCurvature{}` | A linear model, as in `Slp`. |

#### BFGS and L-BFGS

Both methods estimate curvature from changes in the Lagrangian gradient
after accepted steps. Use them when second derivatives are expensive.

- **BFGS** preserves the stage structure of a control problem, so it works
  with Riccati recursion. Full BFGS also works with dense NLPs. A general
  sparse NLP layout has no space for the dense update.
- **L-BFGS** works with sparse NLPs. On a control problem its update couples
  stages, so use an LDL factorization in place of Riccati. `FilterSqp` and
  `FunnelSqp` expand the low-rank update into a dense matrix for the QP. They
  accept it for dense NLPs, and for other problems with at most 100 step
  variables, unless `kInterior` solves the QP of a control problem. Above that
  size, they need `NoConvexification` and a `QpSolver` with the backend `kPiqp`
  and without `equality_step`.

```cpp
auto stagewise = slop::presets::InteriorPoint();
stagewise.curvature = slop::QuasiNewton{};

auto limited = slop::presets::InteriorPoint();
limited.curvature = slop::LBfgs{.memory = 10};
limited.subproblem = slop::Ldl{};
```

The default BFGS update uses damping to preserve positive definiteness.
Both configurations also support symmetric rank-one (SR1) updates, which
allow indefinite curvature. Set `.update = slop::SecantUpdate::kSr1` in
either initializer, before `.memory` if present.

#### Dynamics Hessians

`InteriorPoint`, `FilterSqp`, `FunnelSqp`, `ProximalAl`, `Ddp` and `Newton`
request dynamics curvature by default on compatible control problems.
`Slqp` uses it in the quadratic step after the linear program. `Slp` uses
only first derivatives. `LevenbergMarquardt` defaults to Gauss–Newton and
also accepts `ExactHessian`. When the exact Hessian is indefinite,
`ProximalAl` falls back to Gauss–Newton only if the guess has no multipliers.

To measure the effect of the dynamics Hessian alone, keep the second
derivatives of costs and constraints enabled.

```cpp
auto config = slop::presets::InteriorPoint();
config.curvature = slop::ExactHessian{.dynamics = false};
```

See [Dynamics derivatives](problems.md#dynamics-derivatives) for automatic
differentiation and the matrix layout.

### DDP variants

Start with `auto config = slop::presets::Ddp();`. The preset uses exact
curvature, computes feedback gains with Riccati recursion and simulates
the initial controls. It treats dynamics as exact equations and uses an
augmented Lagrangian (AL) for control and state bounds, path constraints
and terminal targets.

| Choice | What changes | When to use it |
| --- | --- | --- |
| iLQR | Gauss–Newton curvature | Second derivatives of the dynamics are expensive or unavailable. |
| FDDP-style rollout | Keep the guessed states and close dynamics gaps gradually | You have a useful state trajectory that the initial controls cannot reproduce. |
| Box-DDP | Solve a box QP at each stage and clamp after feedback | A control must stay within its limits even when you stop early. |
| ProxDDP-style method | Start from `slop::presets::ProximalAl()` | You want AL on the dynamics too. This preset takes a linear step. |

Curvature and rollout are independent. For example, combine iLQR with
gradual gap closure and hard control bounds in one rollout setting.

```cpp
auto config = slop::presets::Ddp();
config.curvature = slop::GaussNewton{};
config.step = slop::NonlinearRollout{
    .close_gaps_gradually = true, .box_controls = true};
```

On staged problems, `ProximalAl` penalizes gaps in the dynamics, much like
Aligator’s ProxDDP. It also works on general nonlinear programs. The FDDP
option applies only to nonlinear rollouts.

### Hard actuator limits in DDP

For componentwise limits set with `SetControlBounds`, use the
control-limited backward sweep. Start from the DDP preset.

```cpp
auto config = slop::presets::Ddp();
config.step = slop::NonlinearRollout{.box_controls = true};
```

As in [Tassa et al.](https://roboti.us/lab/papers/TassaICRA14.pdf), each stage
minimizes its quadratic model inside the box. When one control saturates, the
backward pass can adjust the others to compensate.

In Python, use `config.step = slop.NonlinearRollout(box_controls=True)`.
The solver projects the initial controls and each rollout command, including
feedback, before evaluating the dynamics. A valid iterate therefore respects
the input limits even at an iteration limit. State bounds, path constraints
and terminal targets still use the augmented Lagrangian and can be violated
at an early exit. Check the status and residuals before using a plan.
Project commands again if applying the returned gains to a different state.

Box controls require a fully specified initial state, Euclidean states
and no shared decision parameters. Set a
terminal target with equal state bounds or an AL equality row. Keep the preset's
line search without corrections, exact dynamics and no restoration. The [lane
change](../examples/box_ddp.cc) combines input limits with a speed-dependent
lateral acceleration limit. Run `tools/tw time box_ddp 201` to compare against
ordinary DDP on the same starts. The argument sets the number of timed solves
per case and method.

### Step computation

An equality-constrained step solves the Karush–Kuhn–Tucker (KKT) equations.
The matrix layout determines which factorization can exploit its structure.
Riccati recursion exploits the coupling between neighboring stages.
DDP uses it to compute feedback gains. SQP can use it inside the quadratic
program (QP) that determines the step.

For an optimal control problem with more than 100 scalar step variables,
slop's default QP solver uses an interior-point method and solves each
Newton system by Riccati recursion. For 100 or fewer, slop selects DAQP.
The count includes state increments, controls and shared parameters.

To use Riccati inside SQP even on a small control problem, select the
interior-point QP solver explicitly.

```cpp
auto config = slop::presets::FilterSqp();
config.subproblem = slop::QpSolver{.backend = slop::QpBackendType::kInterior};
```

If `FilterSqp` struggles with contact constraints written as bounds on
products, try PIQP for its subproblems. For models without stages, `kInterior`
selects slop's own interior-point method. It is more reliable than PIQP at
tight tolerances, but slower.

```cpp
auto config = slop::presets::FilterSqp();
config.subproblem = slop::QpSolver{.backend = slop::QpBackendType::kPiqp};
```

With `AugmentedLagrangian`, the penalty grows by the factor `growth` whenever
the violation falls too slowly. If most iterations pass while it grows, set
`initial_penalty` to 100 or 1000 before changing `growth`. A high initial
penalty can lead to a different local solution. If `ProximalAl` reaches its
iteration limit on a swing-up, start from a guess at rest or raise
`max_iterations`.

Call [`CheckConfig`](../slop/solver/check_config.h) to list incompatible
settings for a validated problem. `Solver::Create` checks both the model and
the settings. `result.config` records the choices slop actually used. Save
`ToText(result.config)` to reproduce them with `ConfigFromText`.

## When a solve ends

Check `result.status` before using the trajectory. The table uses Python
names. C++ adds a `k` prefix, as in `slop::SolveStatus::kConverged`.

| Status | Interpretation |
| --- | --- |
| `Converged` | All first-order tests pass at the requested tolerances. Without constraint rows, `LevenbergMarquardt` also reports it when the gradient is as small as the rounding of the variables allows, even above `tolerances.dual`. A nonconvex model may have other solutions. |
| `Acceptable` | The point meets looser tolerances. Check the errors against your application. |
| `LocallyInfeasible` | The solver found no local improvement in feasibility, or found contradictory bounds, which `result.message` names. Check bounds and try another starting point. |
| `Unbounded` | The cost appears to decrease without limit at feasible points. Check the objective sign and missing limits. |
| `MaxIterations` or `TimeLimit` | The solve reached its budget. Inspect the last point before reusing it. |
| `Stopped` | An observer requested termination. |
| `NumericalFailure` | Read `result.message` for the failing evaluation or operation. |

### Residuals

`result.residuals` reports three errors. The default tolerance for each is
`1e-6`.

- **Primal** measures the largest violation of a hard bound, constraint or
  dynamics equation in the original units.
- **Dual** measures the largest absolute entry of the Lagrangian gradient
  divided by the multiplier scale.
- **Complementarity** measures the largest absolute product of a multiplier
  and the distance to its bound, divided by the same scale.

The scale is the larger of 1 and the mean absolute multiplier divided by 100.
The default unscaled limits are `1e-3` for stationarity and `1e-4` for
complementarity. The default `acceptable_factor` is 100. See
[`SolveResult`](../slop/solver/results.h) for the statistics and timing fields.

A small primal error alone says that the point is feasible. If the dual
error stays large, check the derivatives and the units of each term.
If primal error stays large, evaluate the constraints at the initial guess
and check the largest violations first. For a trajectory, compare the
predicted next state with the stored state at each stage.

## Model predictive control

In the [cart example](../examples/python/mpc.py), each solve plans two seconds
ahead. The controller applies the first 100 milliseconds of the plan, measures
the state and solves again.

```python
guess = solver.MakeTrajectory()
for state in measurements:
    solver.SetInitialState(state)
    plan = solver.Solve(guess)
    if plan.status != slop.SolveStatus.Converged:
        break
    apply_control(plan.solution.control(0))
    guess = plan.solution
    guess.ShiftHorizon()
```

`measurements` and `apply_control` come from the application. Decide how to
handle an incomplete solve before deploying a controller. `ShiftHorizon` moves
the states, controls and multipliers forward by one sample. It repeats the
last running stage and keeps the terminal stage. See
[`Trajectory`](../slop/problem/trajectory.h) for stage-size restrictions.

Reuse the solver while dimensions and sparsity stay the same. All bounds may
change between solves. With a contact schedule, for instance, a foot force has
limits of zero in swing and others in stance.
Use `SetLimits` to adjust the budget between solves. In C++, the overload
`Solve(guess, &result)` reuses the previous result's storage. The solver checks
the time limit between evaluations and between factorizations, so a single one
can overrun it.

If the controller does not use `result.gains`, set `config.feedback_gains` to
false, which saves most solvers a factorization at the end of each solve.

## Moving horizon estimation

The [C++](../examples/mhe.cc) and [Python](../examples/python/mhe.py)
examples estimate a drifting sensor bias from the last five readings.
The state is the bias and the control slot holds an unknown disturbance.
With four intervals there are five states and four disturbances.

| Term | Where to put it | Example |
| --- | --- | --- |
| Arrival cost | Residual at stage zero only | `x[0] - prior` |
| Measurement error | Residual at every stage, including the terminal one | `x[k] - reading[k]` |
| Process noise | Residual at each running stage | `sqrt(2) * w[k]` |
| State transition | Dynamics at each running stage | `x[k+1] = x[k] + w[k]` |

Call [`FreeInitialState()`](problems.md#free-initial-state) so the readings
can move the start away from the prior. The residuals are divided by their
standard deviations. For this staged problem, `InteriorPoint` selects
[Riccati](internals.md#riccati-recursion) automatically.

After a successful solve, `solution.state(4)` estimates the current bias.
`solution.state(0)` estimates the oldest bias using the entire window.
Shift the guess with `solution.ShiftHorizon()` and update the readings
between solves. The stages stay in place so the arrival cost stays at
stage zero. Shifting the guess alone does not update the prior.

To avoid counting overlapping readings twice, update the prior using only
the departing reading. Here the prior and measurement each have variance
one, so their means receive equal weight. The posterior variance is one
half. Adding the process variance of one half restores the prior variance
to one for the next window. This gives `prior = (prior + oldest_reading) / 2`.
Other noise models need their own arrival update. Both programs check each
current estimate against a Kalman filter that processes every reading once.

## Observers

Attach `ProgressPrinter` for an iteration log. For custom reporting, implement
an [observer](../slop/solver/observer.h) and subscribe to iterations, trial
steps or subproblems. Only C++ observers receive subproblems. Iteration zero
is the starting point. Copy any values you need after the callback returns.
The [observer example](../examples/observer.cc) shows how to collect data and
request an early stop.
