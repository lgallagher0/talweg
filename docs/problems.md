# Stating problems

The three problem types are stated [as formulas](../README.md#problems) elsewhere. This
page says how to write their functions, derivatives and structure. The headers in
`talweg/problem/` are the reference.

## Functions and derivatives

A builder takes one term per cost, residual or constraint. A term is one of these:

| Term | Derivatives |
| --- | --- |
| `Autodiff(size, f)` | Exact, first and second. `f` is a template over its arguments (`auto&&`), and `size` is its number of outputs |
| A function and `FiniteDifference{}` | Central differences, one-sided next to a bound of a variable |
| A `StageTerm` or `BlockTerm` of your own | Whatever it writes. The library takes differences for a missing Jacobian or Hessian |

The arguments of `f` come in this order, and the last is always the output:

| Used in | `Autodiff` calls |
| --- | --- |
| Terms on blocks of an `NlpBuilder` | `f(block_1, block_2, ..., out)`, blocks in the order of `{x, y}` |
| Stages and phases | `f(x, u, out)`, or `f(x, u, p, out)` to read the parameters |
| `SetAcceleration`, `IntegrateAcceleration` | `f(q, v, u, a)`, or `f(q, v, u, p, a)`, for `x = [q, v]` |

Outputs start at 0. Write a constant with `out[0] += 1.0`; `out[0] = 1.0` does not
compile, because Ceres's `Jet` cannot be assigned a plain number.

`FiniteDifference{}` goes where the derivative would, and only `StageBuilder` and the
functions of all of `x` in `NlpBuilder` take it. A stage's function gets the whole point:

```cpp
auto pendulum = [](const talweg::StagePoint& at, talweg::VectorRef next) {
  next[0] = at.x[0] + 0.05 * at.x[1];
  next[1] = at.x[1] + 0.05 * (at.u[0] - 9.81 * std::sin(at.x[0]));
};
swing.SetDynamics(/*size=*/2, pendulum, talweg::FiniteDifference{});
```

`AddResidual`, `AddConstraint` and `AddCost` are alike, the last without a size. For a
`Phase` or a block, derive a term whose `has_jacobian()` returns false.

Terms with different sources can be mixed. If the gradient of one cost comes from
finite differences, so does the gradient of all plain costs. Noise in finite differences
limits how small `config.tolerances.dual` can be.

A function that is not defined at a point writes NaN or infinity there. The solver then
shortens its step. If it happens at the guess, the solve ends with
`kNumericalFailure` and a message that names the function, stage and row.

`CheckDerivatives(problem, x)` compares your derivatives with finite differences. It
finds wrong and forgotten entries and entries outside the sparsity pattern.

## Equations, ranges and bounds

State an equation with `Equal(b)`, or with equal lower and upper bounds. Two opposite
inequalities describe the same set but leave a barrier method no interior. On 200 random
convex control problems of 6 stages, `InteriorPoint` solves all of them with `Equal`, in a
median of 10 iterations. With two inequalities 121 converge, and the median over all 200
is 74 iterations. The other 79 end as `kAcceptable`, with an objective up to 0.44% too
high. `FilterSqp`, `ProximalAl`, `Ddp` and `LevenbergMarquardt` solve all 200 either way.

A variable with equal bounds is held at that value by every method. `Ddp` can then leave
a gap in the dynamics before that state, which later iterations close.

A limit on one variable should be a bound, not a constraint: see
[how each kind is enforced](../README.md#methods). Bounds are always hard. They can be
violated during a solve by augmented Lagrangian methods, and states can leave them in a
simulation.

## Soft constraints

A constraint with a penalty may be violated at that price:

```cpp
stage.AddConstraint("clearance", hand, {.lower = 0.02},
                    talweg::L1Penalty{.weight = 100.0});
```

With `v` the distance to the allowed range and `w` the weight, `L1Penalty` adds `w |v|` to
the objective for each row, and `L2Penalty` adds `w/2 v^2`. An L1 penalty with a weight
above the constraint's multiplier gives the same solution as the hard constraint, if that
has one. Soft constraints do not count as violations in the stopping test.

## Nonlinear programs

`NlpBuilder` has two styles. With blocks of variables, each term names the blocks it
depends on, and the library derives the sparsity pattern:

This is problem 71 of Hock and Schittkowski, from [nlp.cc](../examples/nlp.cc):

```cpp
auto cost = [](auto&& x, auto&& out) {
  out[0] = x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2];
};
auto product = [](auto&& x, auto&& out) {
  out[0] = x[0] * x[1] * x[2] * x[3];
};
auto sphere = [](auto&& x, auto&& out) { out[0] = x.squaredNorm(); };

// Terms name the blocks of variables that they depend on. Here there is one.
// The first argument of Autodiff is the number of outputs.
talweg::NlpBuilder builder;
const talweg::BlockId x =
    builder.AddVariables(4, {.lower = 1.0, .upper = 5.0});
builder.AddObjective("cost", talweg::Autodiff(1, cost), {x});
builder.AddConstraint("product", talweg::Autodiff(1, product),
                      {.lower = 25.0}, {x});
builder.AddConstraint("sphere", talweg::Autodiff(1, sphere),
                      talweg::Equal(40.0), {x});

// Mistakes in the problem or the config are reported here.
auto solver =
    talweg::Solver::Create(builder.Build(), talweg::presets::InteriorPoint());
if (!solver.ok()) {
  std::fprintf(stderr, "%s\n", solver.status().ToString().c_str());
  return 1;
}
solver->AddObserver(std::make_shared<talweg::ProgressPrinter>());
const talweg::SolveResult result =
    solver->Solve(Eigen::Vector4d(1.0, 5.0, 5.0, 1.0));
```

`result.status` says how the solve ended and `result.solution.x` is the answer. With
several blocks, each term lists the ones it uses:

```cpp
talweg::NlpBuilder builder;
const talweg::BlockId pose = builder.AddVariables(talweg::Euclidean(6));
const talweg::BlockId point = builder.AddVariables(3);
builder.AddResidual("distance", talweg::Autodiff(1, distance),
                    talweg::Huber{.delta = 1.0}, {pose, point});
builder.AddConstraint("clearance", talweg::Autodiff(1, height),
                      {.lower = 0.02}, {pose});
return builder.Build();
```

`pose.In(result.solution.x)` finds a block in the solution. For small dense problems,
functions can also take the whole of `x`:

```cpp
talweg::NlpBuilder builder(/*num_variables=*/4);
builder.SetBounds(lower, upper);
builder.SetObjective(f, gradient);  // Analytic.
builder.AddConstraint("product", 1, product, talweg::FiniteDifference{},
                      {.lower = 25.0});
builder.AddConstraint("sphere", 1, sphere, sphere_jacobian,
                      talweg::Equal(40.0));
builder.SetHessian(talweg::FiniteDifference{});  // Or a function, or neither.
return builder.Build();
```

Without `SetHessian`, choose `QuasiNewton`, `LBfgs` or `GaussNewton` as the curvature.

To share work between functions, or to fill a sparse matrix yourself, derive from
[`Nlp`](../talweg/problem/nlp.h). It has one method per function, each with a derivative
that is null when it is not needed, and `NewPoint`, which is called before the first
evaluation at each new `x` and is the place to compute what several functions use. For a
large problem, set the layout of its structure to `SparseLayout` with the pattern of each
matrix. `DetectSparsity` finds a pattern by probing a small instance; branches in your
code can hide entries from it.

## Least squares

Each call of `AddResidual` adds `w/2 ρ(|r|^2)`. A robust loss acts on the
whole block, so give each measurement its own:
[robust_fit.cc](../examples/robust_fit.cc). State squared errors as residuals, not as a
plain cost. Gauss-Newton and Levenberg-Marquardt methods need them.

Existing `ceres::CostFunction`, `ceres::LossFunction` and `ceres::Manifold` objects
become terms with `FromCeres`. `CeresImport::Add` takes a whole `ceres::Problem`, with
its bounds and constant blocks, and constraints can be added afterwards. Both are in
[talweg/ceres/ceres.h](../talweg/ceres/ceres.h), which also says how the two libraries
store quaternions. Imported terms have no second derivatives.

## Control problems in continuous time

`Phase` takes the motion as a differential equation and costs per second. This cart with
a pole swings up in 2 seconds; its state is the position, the angle and their rates:

```cpp
talweg::Phase swing(talweg::Euclidean(4), /*num_controls=*/1);
swing.SetAcceleration(talweg::Autodiff(2, acceleration));
swing.AddResidual("effort", talweg::Autodiff(1, effort));
swing.AddCost("away", talweg::Autodiff(1, away));
const Eigen::Vector4d limit(talweg::kInfinity, talweg::kInfinity,
                            talweg::kInfinity, 6.0);  // Of the turning rate.
swing.SetStateBounds({.lower = -limit, .upper = limit});
swing.SetControlBounds({.lower = -20.0, .upper = 20.0});
```

```cpp
talweg::OcpProblem problem(Eigen::Vector4d::Zero());
swing.AddStages({.intervals = 20, .duration = 2.0, .steps = 5}, &problem);
problem.AddStage(goal.Build());
```

Take as many intervals as the control needs, and raise `steps` until the motion is
accurate. Steps cost evaluations only; intervals enlarge the problem. `points` lets
costs and constraints count at fewer points than there are steps. With dynamics that
amplify small errors, intervals have to be short, because the solver controls the state
only at their starts.

| Scheme | Use | Work per step |
| --- | --- | --- |
| `kRk4`, the default | Most problems. Order 4 | 4 calls of the rate |
| `kSemiImplicitEuler` | Mechanical systems in many short steps. Needs `SetAcceleration`. Order 1 | 1 call |
| `kEuler` | Models that were made for it. Order 1 | 1 call |
| `kRadau5` | Stiff dynamics, where a part settles much faster than a step. Order 5 | Newton's method on 3 states |

A phase becomes [this discrete problem](../README.md#optimal-control).
With `kRk4` its cost is the trapezoidal rule, which has order 2. The Euler schemes count
the cost at the starts of steps. `kRadau5` counts costs and constraints at the points
that it solves for, three in each step.

`IntegrateAcceleration` in a `StageBuilder` uses `kSemiImplicitEuler` unless told
otherwise, which has order 1. `Phase` and `Integrate` use `kRk4`.

A phase checks its constraints at the start of every step and not at its own end. What
holds at the end belongs to the stage after it. For several phases, call `AddStages` of
each on the same problem.

The duration can be a parameter that the solver chooses. Give it a positive lower bound
and a guess:

```cpp
move.AddStages({.intervals = 10,
                .duration = talweg::StepLength::Parameter(0),
                .steps = 2},
               &problem);
problem.AddStage(goal.Build());
problem.SetParameterBounds({.lower = 0.1});
talweg::Trajectory guess = problem.MakeTrajectory();
guess.parameters()[0] = 1.0;
```

A soft constraint pays at each checked point and not per second, so the same weight
pushes harder when there are more steps. With a variable duration, residuals can use only
`LeastSquares`.

### Guesses

`MakeTrajectory` puts the initial state in every stage and zeros in the controls. Fill in
something better with `state(k)`, `control(k)` and `parameters()`:

```cpp
for (int k = 0; k <= 30; ++k) {
  const double angle = std::numbers::pi * k / 30;
  guess.state(k) = Eigen::Vector3d(1.5 * std::sin(angle),
                                   1.5 - 1.5 * std::cos(angle), angle);
  if (k < 30) guess.control(k)[0] = 1.0 / 1.5;
}
```

This is a half circle for a car that has to come back beside its start in the least time.
`InteriorPoint` takes 8 iterations from it, and 18 from the default with the same
duration. The guess does not have to obey the dynamics.

## Control problems stage by stage

`StageBuilder` states one stage: its dynamics, costs, constraints and bounds.
`Integrate` turns a differential equation into the dynamics of a stage, and
`RunningCost` multiplies a cost per second by the length of the interval.

```cpp
const auto h = talweg::StepLength::Parameter(0, 1.0 / 40);
talweg::StageBuilder move(talweg::Euclidean(2), /*num_controls=*/1,
                          /*num_parameters=*/1);
move.SetDynamics(talweg::Integrate(talweg::Autodiff(2, cart), h));
move.AddCost("effort", talweg::RunningCost(talweg::Autodiff(1, effort), h));
move.SetControlBounds({.lower = -1.0, .upper = 1.0});
```

`problem.AddStages(stage, n)` appends `n` copies. Each copy is an object of its own, so
stages can be evaluated in parallel. Stages can differ in all sizes, as long as the
dynamics of one produce the state of the next.

The first state is fixed to the value given to `OcpProblem`. `FreeInitialState` frees
some of its entries or all; their value then comes from the guess, within the bounds of
the first stage.

These need a change of the problem:

- A cost or constraint that links neighboring stages: add the earlier state or control to
  the state.
- Periodic motion: free the initial state, carry a copy of it as constant states, and
  equate the last state with the copy.
- An implicit integrator other than `kRadau5`: solve for the next state inside the
  dynamics and differentiate the solution. Collocation with states inside the interval as
  variables is possible as extra controls with equations, or as a sparse `Nlp`.

### Sharing work between terms

`Share` registers a computation that runs once per point, before the terms that read it:

```cpp
struct ForwardKinematics {
  void Compute(const talweg::StagePoint& at) { hand = at.x.head(2); }
  Eigen::Vector2d hand;
};
```

```cpp
auto kinematics = stage.Share(ForwardKinematics());
const auto hand =
    std::make_shared<HandError>(kinematics, Eigen::Vector2d(1.0, 0.0));
stage.AddResidual("hand", hand, talweg::LeastSquares{.weight = 10.0});
```

`HandError` is a `StageTerm` that keeps the handle and reads `kinematics_(shared).hand`.
In a stage with `Integrate`, only a single Euler step can read shared values; in a
`Phase` every scheme can.

For full control, derive from [`Stage`](../talweg/problem/stage.h), which has the same
methods as `Nlp` for one stage.

## States on manifolds

A `Manifold` defines how a step changes a point. The library has `Euclidean(n)`,
`UnitQuaternion()`, `Constant(n)` and `Product({...})`; a floating-base robot with `n`
joints is `Product({Euclidean(3), UnitQuaternion(), Euclidean(n)})`. Quaternions are
stored as (x, y, z, w), and a step is a rotation vector in the body frame.

- Derivatives are taken with respect to steps. `Autodiff` converts by itself.
- Entries of a quaternion cannot have bounds, so one number for a whole state or block
  with a quaternion is refused. Give one number per entry, infinite for the quaternion.
  Write limits on an orientation as a constraint.
- `Phase` and `Integrate` do not support manifolds. Write the step yourself.
- Exact Hessians of the dynamics leave out the curvature of the difference between the
  predicted and the actual next state. The error is proportional to that gap and vanishes
  at a solution.

## Threads

`config.threads` is the number of threads that evaluate stages or blocks and eliminate
points of a bundle adjustment. Results are the same, bit by bit, for every number. With
more than one, a stage may write only to its own members, and terms, which are shared,
must be safe to call from several threads at once. Stages with little work can get slower.
