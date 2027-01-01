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
sets the tradeoff against other costs. Presets with a QP or LP solver, such as
`FilterSqp`, refuse `L2Penalty`. A solver can converge with a nonzero
soft constraint violation. `result.objective` includes these charges.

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

The [loss definitions](../slop/problem/loss.h) give the formulas.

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

### Free initial state

By default, the constructor fixes the entire first state. Suppose a cart
starts at position 1 and you want to choose its launch velocity to minimize
the effort of reaching a target. With state `[position, velocity]`, write

```python
problem = slop.OcpProblem([1.0, 0.0])
problem.FreeInitialState([1])  # Velocity starts at a guess of zero.
```

The C++ call is `problem.FreeInitialState({1});`. Indices are zero-based
[tangent coordinates](#manifolds). Repeated calls free additional coordinates.
To optimize the whole starting state, call `problem.FreeInitialState()` with
no arguments. This also frees new coordinates if a horizon shift changes
the state dimension.

Choose the free coordinates before creating a trajectory or solver. The
constructor still needs a valid point to seed `MakeTrajectory()`. Change
`guess.state(0)` to try another starting guess. `SetInitialState` changes
the reference for fixed coordinates.

State bounds of the first stage apply only to free coordinates. A fixed
coordinate ignores its bounds, even if the given value violates them.
Constraints added with `AddConstraint` have no such exception. A hard
constraint on a fixed coordinate makes the problem infeasible if the given
value violates it.

For an uncertain starting point, add a residual at stage zero as in
[moving horizon estimation](methods.md#moving-horizon-estimation).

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
| `scheme` | Selects the integrator. The default is `kRk4`. |
| `steps` | The integrator advances this many times per interval. |
| `points` | Selects where to evaluate costs and constraints. A positive count must divide `steps`. |
| `spacing` | Sets relative interval lengths. The default gives equal lengths. |
| `duration` | Sets the total phase length. Use `StepLength::Parameter(i)` with a positive lower bound to optimize it. |

![An obstacle lies between two grid nodes. Sampling inside the interval reveals the collision.](pictures/steps_inside_intervals.svg)

A path can cross an obstacle between samples. Increase `steps` with the
default `points = 0` to check intermediate states. Increase `intervals` if
the controller needs to change direction more often. Validate the resulting
motion by simulating it on a finer grid.

Choose the integrator with `scheme`.

| Scheme | Order | Use |
| --- | --- | --- |
| `kEuler` | 1 | Fine grids |
| `kSemiImplicitEuler` | 1 | Mechanical systems. Requires `SetAcceleration`. |
| `kHeun` | 2 | Short steps, when half the evaluations of `kRk4` matter more than accuracy |
| `kRk4` | 4 | Most problems |
| `kRadau5` | 5 | Stiff dynamics. The rate must supply a Jacobian. |

`kRadau5` is Radau IIA collocation. It solves for three states inside each
step, so they do not become variables in the optimization. With the default
sampling, costs and constraints are also evaluated at those states. The
[continuous-time example](../examples/continuous_time.cc) compares it with RK4.

[`Phase`](../slop/problem/phase.h) integrates running costs over time. Soft
penalties apply once per sample, so doubling the sample count can change their
total weight. Add terminal constraints explicitly, even if a similar bound
applies throughout the phase.

### Discrete dynamics

Use `StageBuilder::SetDynamics` when you already have a transition function.
The [cart controller](../examples/python/mpc.py) constructs a transition with
`Integrate` and repeats the same stage 20 times. Use different stages when
the dynamics, cost or number of controls changes over time.

### Manifolds

All solver presets support manifold-valued states. Pass a
[`Manifold`](../slop/problem/manifold.h) to `StageBuilder` or `Phase`.
`Autodiff` operates on point coordinates. slop expresses the resulting
derivatives in tangent coordinates.

A discrete transition returns a point. A continuous-time rate returns a
tangent vector at the current point. For `UnitQuaternion()`, the state is
$(x,y,z,w)$ in Eigen order and the rate is body angular velocity. For an
angular acceleration model, use `Product({UnitQuaternion(), Euclidean(3)})`
and `SetAcceleration`.

Each integration step uses local coordinates around its starting point.
Choose enough steps to stay within that chart, for example less than half
a turn per step for rotations. The integrators propagate Jacobians. On
manifolds, slop uses finite differences for Hessians of integrated dynamics,
costs and constraints. Integrated residuals use Gauss–Newton.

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

The [humanoid example](../examples/g1_hurdle/problem.cc) builds each phase of a
jump with one function. Without the limits on torques, joints and the height of
the feet, it reads

```cpp
void AddMotion(const Feet& feet, const slop::Grid& grid,
               slop::OcpProblem* problem) {
  slop::Phase phase(States(), kJoints);
  auto robot = phase.Share(RobotPoint(model, feet, RobotPoint::kMotion));
  phase.SetRate(std::make_shared<Rate>(robot));
  phase.AddResidual("tracking", std::make_shared<Tracking>(reference));
  phase.AddConstraint("clearance", std::make_shared<Clearance>(robot, *model),
                      {.lower = 0.0});
  phase.AddConstraint("grip", std::make_shared<Grip>(robot, feet, weight),
                      {.lower = 0.1});
  phase.AddStages(grid, problem);
}
```

With `.steps = 4`, RK4 computes `RobotPoint` at 16 points of each interval. The
constraints read it at the start of each step. The tracking cost also counts at
the end of the interval, which takes one more computation.

### Dynamics derivatives

`Autodiff` supplies first and second derivatives for discrete transitions
and continuous rates. The built-in integrators propagate both through
each step for Euclidean states, and first derivatives on manifolds.

For dynamics and other nonlinear constraints, slop accumulates the
multiplier-weighted Hessian $\sum_i \lambda_i \nabla^2 c_i$ in a dense
block per stage. The full trajectory remains block sparse. Custom terms
add the lower triangle in [`StageTerm::AddHessian`](../slop/problem/terms.h).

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
