# Modeling problems

A model specifies the variables, what to minimize and which conditions a
solution must satisfy. Build the model first. You can then compare solvers
without changing the equations.

## Nonlinear programs

The [HS71 example](../examples/nlp.cc) has four variables. Each lies in
the interval [1, 5]. Their product must be at least 25, and their squared
length must equal 40.

```cpp
auto cost = [](auto&& x, auto&& out) {
  out[0] = x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2];
};
auto product = [](auto&& x, auto&& out) {
  out[0] = x[0] * x[1] * x[2] * x[3];
};
auto sphere = [](auto&& x, auto&& out) { out[0] = x.squaredNorm(); };

slop::NlpBuilder builder;
auto x = builder.AddVariables(4, {.lower = 1.0, .upper = 5.0});
builder.AddObjective("cost", slop::Autodiff(1, cost), {x});
builder.AddConstraint("product", slop::Autodiff(1, product), {.lower = 25.0}, {x});
builder.AddConstraint("sphere", slop::Autodiff(1, sphere), slop::Equal(40.0), {x});
```

`AddVariables` returns a `BlockId`. Pass each function the blocks it reads,
in argument order. The builder uses those dependencies to determine the
sparsity pattern. After a solve, `x.In(result.solution.x)` returns the entries
for that block.

```cpp
auto solver = slop::Solver::Create(builder.Build(), slop::presets::InteriorPoint());
if (!solver.ok()) {
  std::cerr << solver.status() << '\n';
  return 1;
}
auto result = solver->Solve(Eigen::Vector4d(1, 5, 5, 1));
if (result.status == slop::SolveStatus::kConverged) {
  std::cout << x.In(result.solution.x).transpose() << '\n';
}
```

For a small dense problem in C++, `NlpBuilder(n)` takes functions of the
entire vector. For direct control over sparse storage, implement
[`Nlp`](../slop/problem/nlp.h).

### Functions and derivatives

In C++, `Autodiff(m, function)` expects a function that writes *m* entries
into its last argument. Use generic arguments so the same expression works
with real numbers and automatic differentiation types.

In [Python](../examples/python/nlp.py), wrap a CasADi function. For instance,
the squared length in the example above takes one vector and returns a scalar.

```python
import casadi as ca
import slop

v = ca.SX.sym("v", 4)
sphere = ca.Function("sphere", [v], [ca.sumsqr(v)])
builder = slop.NlpBuilder()
x = builder.AddVariables(4, slop.Bounds(lower=1.0, upper=5.0))
builder.AddConstraint("sphere", slop.Casadi(sphere), slop.Equal(40.0), [x])
```

For hand-coded derivatives, call [`CheckDerivatives`](../slop/problem/check_derivatives.h)
at a representative point before moving the model into the solver. It compares
derivatives against finite differences. Try several points if the model
has branches or symmetries that make some derivatives vanish.

### Bounds and soft constraints

A scalar bound applies to every entry. A vector bound must match the output
size. Omit a side to leave it unbounded, or use infinity for individual
entries. `Equal(value)` sets both sides to the same value.

Use a hard constraint for a requirement. For a preference, pass a penalty as
the final argument to `AddConstraint`. Suppose a delivery should arrive by
noon. If it arrives *v* minutes late, `L1Penalty` charges *w v* and
`L2Penalty` charges *w v² / 2*. Early arrivals cost nothing. The weight *w*
sets the tradeoff against other costs. A solver can converge with a nonzero
soft constraint violation.

## Least squares

The [curve fit](../examples/python/robust_fit.py) estimates *a*, *b* and *c*
in the model `y = a exp(−bt) + c`. The first value is known exactly, so
the model includes the equation `a + c = 1`.

```python
builder = slop.NlpBuilder()
curve = builder.AddVariables(3)
p = ca.SX.sym("p", 3)
for t, y in measurements:
    error = ca.Function("error", [p], [p[0] * ca.exp(-p[1] * t) + p[2] - y])
    builder.AddResidual("measurement", slop.Casadi(error),
                        slop.Huber(delta=0.05), [curve])
start = ca.Function("start", [p], [p[0] + p[2]])
builder.AddConstraint("start", slop.Casadi(start), slop.Equal(1.0), [curve])
```

Here `measurements` contains
time and value pairs. Use `curve.In(result.solution.x)` to read the fitted
parameters.

Each residual block contributes half its weight times the loss of its
squared norm. Group the coordinates of a single observation together if you
want to downweight them together. Separate unrelated readings so that one
bad measurement affects only its own weight.

| Loss | Effect of a large residual |
| --- | --- |
| `LeastSquares` | Cost grows quadratically with the residual norm. |
| `Huber` | Cost grows linearly above `delta`. |
| `Cauchy` | Cost grows logarithmically. |
| `Tukey` | Cost stops increasing at `delta`. |

The [loss definitions](../slop/problem/loss.h) give the formulas and derivatives.

### Importing Ceres models

With Ceres installed, link the optional `slop::ceres` target and include
[`slop/ceres/ceres.h`](../slop/ceres/ceres.h). Use `FromCeres` for individual
cost functions, losses or manifolds. To import a whole model, pass the
Ceres problem and an empty builder to `CeresImport::Add`. Keep the Ceres
problem alive while slop uses its functions. Call `Load()` to read the initial
parameters and `Store(result.solution.x)` to write back an accepted solution.

## Optimal control

An `OcpProblem` contains a sequence of stages. Give it an initial state,
add one stage for each control interval, then append a terminal stage.
[The pendulum](../examples/pendulum.cc) has two state variables and one
control. Its terminal stage fixes both the angle and the angular velocity.

### Continuous dynamics

Use `Phase::SetRate` for a first-order differential equation, or
`SetAcceleration` for a state containing positions followed by velocities.
Specify a grid when adding the phase to the problem.

```python
swing.AddStages(slop.Grid(intervals=50, duration=4.0, steps=2), problem)
goal = slop.StageBuilder(slop.Euclidean(2), num_controls=0)
goal.SetStateBounds(slop.Equal([np.pi, 0.0]))
problem.AddStage(goal.Build())
```

| Grid setting | What changes |
| --- | --- |
| `intervals` | Each interval adds a state and a control. The control stays constant within the interval. |
| `steps` | The integrator advances this many times per interval. |
| `points` | Selects where to evaluate costs and constraints. A positive count must divide `steps`. |
| `spacing` | Sets relative interval lengths. The default gives equal lengths. |
| `duration` | Sets the total phase length. Use `StepLength::Parameter(i)` with a positive lower bound to optimize it. |

![An obstacle lies between two grid nodes. Sampling inside the interval reveals the collision.](pictures/steps_inside_intervals.svg)

A path can cross an obstacle between samples. Increase `steps` with the
default `points = 0` to check intermediate states. Increase `intervals` if
the controller needs to change direction more often. Validate the resulting
motion by simulating it on a finer grid.

The default integrator is RK4. The [continuous-time example](../examples/continuous_time.cc)
also uses Radau IIA of order five. With the default sampling, Radau evaluates
terms at its internal collocation points. [`Phase`](../slop/problem/phase.h)
integrates running costs over time. Soft penalties apply once per sample,
so doubling the sample count can change their total weight. Add terminal
constraints explicitly, even if a similar bound applies throughout the phase.

### Discrete dynamics

Use `StageBuilder::SetDynamics` when you already have a transition function.
The [cart controller](../examples/python/mpc.py) constructs a transition with
`Integrate` and repeats the same stage 20 times. Use different stages when
the dynamics, cost or number of controls changes over time.

### Specializing a stage

Consider a robot arm with a tracking cost and a clearance constraint. Both
need the position of the end effector. Computing forward kinematics twice
at each knot adds work to every iteration.

Register a copyable object with `StageBuilder::Share`. Its
`Compute(const slop::StagePoint&)` method updates the kinematics for the
current point. Pass the returned `Shared<T>` handle to both terms.

```cpp
auto kinematics = stage.Share(ForwardKinematics());
auto hand = std::make_shared<HandError>(kinematics, target);
stage.AddResidual("tracking", hand, slop::LeastSquares{.weight = 10.0});
stage.AddConstraint("clearance", hand, {.lower = 0.02});
```

Here `HandError` measures displacement from a reference point, so the
constraint places a lower bound on each displacement component. See the
[arm example](../slop/solver/doc_examples_test.cc) for the definitions.
Inside `Evaluate`, the term reads `kinematics_(shared).hand`. Each stage
has its own copy of the cached data. For continuous dynamics use
`Phase::Share` to share work at intermediate evaluation points as well.

### Dynamics derivatives

With a templated transition function, `stage.SetDynamics(slop::Autodiff(nx, transition))`
provides both the Jacobian and second derivatives. Here `nx` is the number
of stored coordinates in the next state. For continuous models, wrap the
rate function with `Autodiff` as in the [pendulum](../examples/pendulum.cc).
The integrator propagates the derivatives through its steps.

For Euclidean states, the solver needs the Hessian of the dynamics
weighted by the current multipliers. With stage variables
$x_k,u_k,p$ collected in $v$ and dynamics multipliers $\lambda$, the
contribution is

```math
 \nabla_v^2 (\lambda^\top F_k(v))
   = \sum_i \lambda_i\,\nabla_v^2 F_{k,i}(v).
```

The result is one symmetric matrix per stage. Its dimension is the sum
of the state tangent dimension, control dimension and parameter count.
slop uses the lower triangle of a dense block. The full trajectory retains
its [block-sparse structure](../slop/core/stored_matrix.h).
[Autodiff](../slop/problem/autodiff.h) accumulates the weighted entries
directly, so you never need to store a three-dimensional tensor.

A custom [`StageTerm`](../slop/problem/terms.h) can compute this weighted
sum directly. Override `has_hessian()` to return true and add the lower
triangle in `AddHessian`. For a complete custom stage, implement
[`Stage::LagrangianHessian`](../slop/problem/stage.h) to combine the cost,
dynamics and constraint contributions. An empty multiplier vector means
the solver does not need that contribution.

Use `Stage::NewPoint` to update a custom cache and `Stage::StepAccepted`
to record accepted changes. To investigate rejected trials or inspect
a quadratic subproblem, attach an [observer](methods.md#observers) to the
solver. Its callbacks work across presets.

### Initial guesses

Start with `solver.MakeTrajectory()`. Fill `state(k)`, `control(k)` and
`parameters()` with estimates in the model's units. For a path around an
obstacle, initialize the states on the side you intend to pass. Different
initial paths can lead to different local minima.

### Parallel evaluation

The default is one thread. In C++, raise `config.threads` only if your
functions can run concurrently. slop can evaluate separate stages or
variable blocks in parallel. Keep Python models that use CasADi on one
thread. Use each solver instance from one calling thread at a time.

## Manifolds

A pose in three dimensions takes seven numbers to store and six to update.
The position uses three coordinates. A unit quaternion uses four coefficients,
but a rotation has only three degrees of freedom. slop computes the optimization
step in these six independent directions.

```cpp
auto pose = slop::Product({slop::Euclidean(3), slop::UnitQuaternion()});
slop::StageBuilder stage(pose, /*num_controls=*/6);
```

Use the same `pose` with `NlpBuilder::AddVariables` for a pose estimation
problem. In Python, build it with
`slop.Product([slop.Euclidean(3), slop.UnitQuaternion()])`.

A [`Manifold`](../slop/problem/manifold.h) defines how to apply a tangent
step to a point (`Integrate`) and how to recover the step between two points
(`Difference`). For a quaternion $q$, a body-frame rotation vector
$\delta\theta$ gives the update $q^+ = q\,\exp(\delta\theta)$.
Initialize the quaternion to unit length in $(x,y,z,w)$ order. The identity
rotation is $(0,0,0,1)$. Express orientation limits as constraints on the
rotation. Bounds on individual quaternion coefficients are unsupported.

For discrete dynamics, `StageBuilder::SetDynamics` takes a transition that
returns the next point. With `Autodiff`, write the function in the stored
coordinates. slop converts the derivatives to tangent coordinates.
The [rigid-body test](../slop/problem/builder_test.cc) compares these
derivatives with finite differences.

`Phase` and the time integrator `slop::Integrate` require Euclidean states.
For a quaternion state, supply the discrete transition yourself.
