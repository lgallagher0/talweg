# talweg

Talweg is a C++20 library, with Python bindings, for nonlinear programs, nonlinear
least squares and optimal control.

A method is a set of choices: how to form the Hessian, how to enforce each kind of
constraint, how to compute a step and when to accept it. A preset makes all of them,
and each can be changed by itself. The problem is described separately, and its
structure decides which linear solver is used.

Talweg builds on ideas from four solvers:

- [Uno](https://github.com/cvanaret/Uno): a method is a set of independent choices.
- [FATROP](https://github.com/meco-group/fatrop): an interior-point method for control
  whose Riccati recursion keeps the equations of a stage exact.
- [acados](https://github.com/acados/acados), with HPIPM: SQP for control whose QPs keep
  the structure of the stages.
- [Aligator](https://github.com/Simple-Robotics/aligator): a proximal augmented
  Lagrangian method for control, with linear or simulated steps.

[IPOPT](https://github.com/coin-or/Ipopt) and
[Ceres](https://github.com/ceres-solver/ceres-solver) are the references for general
programs and for least squares.

This is version 0.1, and the interface can still change.

Documentation: <https://lgallagher0.github.io/talweg>

## Problems

### Nonlinear programs

```math
\begin{aligned}
\min_{x} \quad & f(x) \\
\text{subject to} \quad & h(x) = 0, \qquad c_{lb} \le c(x) \le c_{ub}, \qquad x_{lb} \le x \le x_{ub}
\end{aligned}
```

| Symbol | Call on `NlpBuilder` |
| --- | --- |
| `x`, `x_lb`, `x_ub` | `x = AddVariables(n, {.lower = x_lb, .upper = x_ub})` |
| `f` | `AddObjective("cost", f, {x})` |
| `h` | `AddConstraint("equation", h, Equal(0.0), {x})` |
| `c`, `c_lb`, `c_ub` | `AddConstraint("range", c, {.lower = c_lb, .upper = c_ub}, {x})` |

Equations and ranges are both `AddConstraint`: `Equal(b)`, or equal lower and upper
bounds, make an equation. A range is one constraint, also when both sides are finite.
Bounds on `x` are separate from `c(x)` because interior point and SQP methods handle
them without an extra row or slack variable; augmented Lagrangian methods penalize
both in the same way.

### Least squares

```math
\min_{x} \quad \tfrac{1}{2} \sum_{i} w_i \, \rho_i\big(\lVert r_i(x) \rVert^2\big)
```

with the same constraints. A problem can have both kinds of cost.

| Symbol | Call on `NlpBuilder` |
| --- | --- |
| `r_i` | `AddResidual("error", r, loss, {x})`, once for each `i` |
| `ρ_i`, `w_i` | `loss`: `LeastSquares{.weight = w}` for `ρ(s) = s`, or `Huber`, `Cauchy`, `Tukey`, `CustomLoss` |

Above a residual norm of `delta`, `Huber` grows like the norm instead of its square and
`Tukey` stays constant. `Cauchy` grows like a logarithm. [loss.h](talweg/problem/loss.h)
has the formulas.

Cost functions, manifolds and whole problems written for Ceres can be used as they are
([ceres.h](talweg/ceres/ceres.h)).

### Optimal control

```math
\begin{aligned}
\min_{x,\, u,\, p} \quad & \sum_{k=0}^{N-1} l_k(x_k, u_k, p) + l_N(x_N, p) \\
\text{subject to} \quad & x_0 \text{ given}, \qquad x_{k+1} = f_k(x_k, u_k, p), \\
& c_{lb,k} \le c_k(x_k, u_k, p) \le c_{ub,k}, \qquad c_{lb,N} \le c_N(x_N, p) \le c_{ub,N}
\end{aligned}
```

This is what the solver sees: stages, each with a state `x_k` and a control `u_k`, and
parameters `p` that all stages share. Stages can differ in functions and sizes.

| Symbol | Call |
| --- | --- |
| `x_0` | `OcpProblem(x_0)` |
| `f_k` | `StageBuilder::SetDynamics` |
| `l_k`, `l_N` | `StageBuilder::AddCost`, or `AddResidual` for a sum of squares |
| `c_k`, `c_lb`, `c_ub` | `StageBuilder::AddConstraint`; for bounds on `x_k` and `u_k`, `SetStateBounds` and `SetControlBounds` |
| `p` | The last argument of `StageBuilder` is their number |
| `N` | `OcpProblem::AddStage` appends one stage, `AddStages` several equal ones |

The stages can also be generated from a problem in continuous time:

```math
\begin{aligned}
\min_{x,\, u,\, p} \quad & \int_0^T l(x, u, p)\, dt + l_N(x(T), p) \\
\text{subject to} \quad & x(0) = x_0, \qquad x'(t) = f(x, u, p), \\
& c_{lb} \le c(x, u, p) \le c_{ub} \quad \text{for all } t
\end{aligned}
```

| Symbol | Call |
| --- | --- |
| `f` | `Phase::SetRate`, or `SetAcceleration` for `q'' = a(q, v, u)` |
| `l` | `Phase::AddCost` or `AddResidual` |
| `c`, `c_lb`, `c_ub` | `Phase::AddConstraint`, `SetStateBounds`, `SetControlBounds` |
| `T`, `N`, `M` | `phase.AddStages({.intervals = N, .duration = T, .steps = M}, &problem)`. `T` can be one of the parameters |
| `l_N` | A last stage from `StageBuilder`, which also holds what must be true at the end |

`AddStages` makes one stage of each interval. The control is constant over the interval,
and an integration scheme, RK4 by default, takes `M` steps inside it. Here `N = 3`, with
`M = 1` above and `M = 5` below:

![Three intervals with an obstacle in the second. With one step, constraints are checked only at the states x_0 to x_3, and the path between them hits the obstacle. With five steps they are also checked at four computed points inside each interval, and the path goes around.](docs/pictures/steps_inside_intervals.svg)

Costs and constraints count at the circles and the squares, and not between them. The
stages together are the problem

```math
\begin{aligned}
\min_{x,\, u,\, p} \quad & \sum_{k=0}^{N-1} \sum_{j=0}^{M} w_{k,j} \, l(x_{k,j}, u_k, p) + l_N(x_N, p) \\
\text{subject to} \quad & x_0 \text{ given}, \qquad x_{k,0} = x_k, \qquad x_{k,j+1} = \Phi_k(x_{k,j}, u_k, p), \qquad x_{k+1} = x_{k,M}, \\
& c_{lb} \le c(x_{k,j}, u_k, p) \le c_{ub}, \qquad j = 0, \dots, M-1
\end{aligned}
```

`Φ_k` is one step of the scheme. The weights `w_kj` are those of the trapezoidal rule: the
length of a step, and half of it at `j = 0` and `j = M`. Constraints stop at `M - 1`
because the point after it is the start of the next interval; at the end of the motion,
only the last stage's constraints hold. Euler's and Radau's schemes use other points and
weights ([phase.h](talweg/problem/phase.h)).

Only `x_k`, `u_k` and `p` are variables. The states inside an interval are computed from
them, so more steps make the motion more accurate and check it at more points, but the
solver still sees `N` stages and the last one.

All intervals of one call take the same number of steps, and `.spacing` changes their
lengths. For a different number along the motion, call `AddStages` again:

```cpp
swing.AddStages({.intervals = 10, .duration = 0.5, .steps = 8}, &problem);
swing.AddStages({.intervals = 15, .duration = 1.5, .steps = 2}, &problem);
```

## Example

A pendulum has to swing up with a motor that is too weak to lift it directly:

```cpp
// A pendulum. The state x is its angle and speed, the control u a torque.
auto rate = [](auto&& x, auto&& u, auto&& dx) {
  dx[0] = x[1];
  dx[1] = u[0] - 9.81 * sin(x[0]);
};
auto torque = [](auto&&, auto&& u, auto&& out) { out[0] = u[0]; };

talweg::Phase swing(talweg::Euclidean(2), /*num_controls=*/1);
swing.SetRate(talweg::Autodiff(2, rate));
swing.AddResidual("torque", talweg::Autodiff(1, torque));
swing.SetControlBounds({.lower = -5.0, .upper = 5.0});
talweg::StageBuilder goal(talweg::Euclidean(2), /*num_controls=*/0);
goal.SetStateBounds(talweg::Equal(Eigen::Vector2d(M_PI, 0.0)));

talweg::OcpProblem problem(/*initial_state=*/Eigen::Vector2d(0.0, 0.0));
swing.AddStages({.intervals = 50, .duration = 4.0, .steps = 2}, &problem);
problem.AddStage(goal.Build());

auto solver = talweg::Solver::Create(std::move(problem),
                                     talweg::presets::InteriorPoint());
solver->AddObserver(std::make_shared<talweg::ProgressPrinter>());
auto result = solver->Solve(solver->MakeTrajectory());
```

![A pendulum swings up](visuals/pictures/pendulum.gif)

The picture shows plans from the iterations, then the answer. The whole program is
[examples/pendulum.cc](examples/pendulum.cc), and
[examples/python/pendulum.py](examples/python/pendulum.py) is the same in Python. More
[examples](examples) show a nonlinear program, a robust fit, model predictive control and
an observer.

## Methods

How three families of presets enforce each kind of constraint:

| Constraint | `InteriorPoint` | `FilterSqp` | `ProximalAl`, `Ddp`, `LevenbergMarquardt` |
| --- | --- | --- | --- |
| Equation, `Equal(b)` | Exact, in the linear system | Exact, in the QP | Penalty with a multiplier |
| Range, `{.lower, .upper}` | Barrier on a slack variable | Constraint of the QP | Penalty with a multiplier, zero while the constraint is inactive |
| Bound on a variable | Barrier on the variable | Bound of the QP | As for a range |
| Dynamics | Exact, in the linear system | Exact, in the QP | `ProximalAl` penalizes them, `Ddp` simulates them, `LevenbergMarquardt` keeps them exact |

`config.equalities`, `config.inequalities` (which includes bounds) and
`config.dynamics` change this separately. `Solver::Create` refuses a combination that
cannot work and says why.

| Your problem | Start with | Remarks |
| --- | --- | --- |
| Has constraints, stages or both | `InteriorPoint` | Also for model predictive control with warm starts |
| Is a sum of squares | `LevenbergMarquardt` | With or without constraints |
| Has functions that cost far more than the linear algebra, and a good guess | `FilterSqp` | Often takes fewer iterations than `InteriorPoint`, each of them slower |
| Has stages, and every iterate must obey the dynamics | `Ddp` | Simulates the controls of the guess first. iLQR and FDDP are [one line away](talweg/solver/presets.h) |
| Has its solution at a vertex, with as many active constraints as variables | `Slp`, `Slqp` | Need HiGHS |

`ProximalAl` penalizes everything, the dynamics included. It solves fewer of our control
problems than `InteriorPoint`.

Stages are factored by a Riccati recursion, sparse problems by a sparse LDL
factorization and small ones by a dense one. The SQP methods use a QP solver for the
same structure. `LevenbergMarquardt` finds the points of a bundle adjustment and
eliminates them first.

## What to expect

[Our measurements](docs/benchmarks.md) are interim. Most were
made on problems that we also used for tuning, and the held-out half of CUTEst has not
been run.

- **IPOPT.** `InteriorPoint` solves about as many problems from CUTEst, from optimal
  power flow and from control. IPOPT is more reliable on robot motions around obstacles.
  On contacts without a given schedule it is ahead or level if complementarity is relaxed
  in steps; with a penalty instead, each solver wins some.
- **FATROP.** On our general control problems, `InteriorPoint` takes about the same time
  in total and solves more of them to the tolerance. The times are also about equal on
  quadrotors and legged robots: FATROP needs more iterations, and each is cheaper.
- **acados.** From a cold start, `FilterSqp` solves more of our general control problems
  than acados, both with its default settings and with the best of 48 that we tried. With
  the latter, acados solves one more of the robot problems. It also takes less time per
  iteration, and for a controller that takes one iteration per sample on a quadruped.
- **Aligator.** `InteriorPoint` took less time on most of the problems we timed, but
  Aligator had only first derivatives of the dynamics. It was faster on an arm and on a
  long horizon with a small model, and faster than `ProximalAl`, which is closest to its
  method, on about half. Its Riccati solver uses several threads; ours one.
- **Ceres.** `LevenbergMarquardt` finds the same costs, and also takes constraints other
  than bounds. It is faster on large bundle adjustments where every camera sees most of
  the points. Ceres is faster on most others and on pose graphs, and has iterative linear
  solvers for very large problems. All of these problems were synthetic.

## More solutions

All three come from `InteriorPoint` and pass a separate check of the optimality
conditions at 1e-6. [visuals/make.py](visuals/make.py) solves them again.

| | | |
| --- | --- | --- |
| ![Quadrotor](visuals/pictures/quadrotor.gif) | ![Arm](visuals/pictures/arm_shelf.gif) | ![Quadruped](visuals/pictures/go2_jump.gif) |
| A quadrotor flies between six spheres and turns by 120 degrees, in 60 intervals. The guess is a straight line. | An arm moves around a bar with limited torques. The guess goes straight through it. | A quadruped jumps forward, with whole-body dynamics and limited torques. The times of contact are given. |

## Build

Talweg runs on macOS on Apple silicon and on Linux on x86-64 and ARM64. It needs CMake
3.28 and GCC 13 or Clang 18, or later.

```sh
# macOS
brew install cmake ninja ccache gcc eigen abseil googletest highs metis ceres-solver
# Ubuntu 24.04: installs packages with apt-get
tools/linux_setup.sh

cmake --preset release
cmake --build build/release
cmake --install build/release --prefix <folder>
```

The first build also downloads and compiles pinned versions of the other dependencies
into `~/.cache/talweg`. HiGHS is optional; without it there are no `Slp` and `Slqp`.

In your own project:

```cmake
find_package(talweg REQUIRED)  # With -DCMAKE_PREFIX_PATH=<folder>
target_link_libraries(my_program PRIVATE talweg::talweg)
```

[examples/find_package](examples/find_package) is a complete one. A Release build uses
every instruction of the machine it is built on; set `-DTALWEG_NATIVE=OFF` for others.
On x86-64 this flag also decides how Eigen aligns memory, so your code gets the same one
from `talweg::talweg`, and a mismatch does not compile.

The Python package needs Python 3.11 or later, numpy, nanobind 3.1 and, for functions
as in the example, [CasADi](https://web.casadi.org):

```sh
cmake --preset release -DTALWEG_PYTHON=ON -DPython_EXECUTABLE=$(which python3)
cmake --build build/release
PYTHONPATH=build/release/python python3 examples/python/pendulum.py
```

There is a `pyproject.toml`, but `pip install .` has not been tested yet.

`tools/site.sh` builds these pages and those in [docs](docs) as a website.

## Limits

- Solutions are local, and so is the verdict that a problem is infeasible.
- Complementarity constraints, as in contacts without a given schedule, have no special
  treatment.
- There are no robot models and there is no collision detection.
- `Phase` and `Integrate` need states that are plain vectors. States on manifolds, such
  as rotations, need a discrete step written by hand.
- Threads evaluate functions and eliminate points of a bundle adjustment. Other
  factorizations use one thread, and small problems can get slower with more.
- Python runs on one thread. Classes of your own for problems, stages and manifolds are
  possible only in C++.

## License

Talweg is under the [MIT license](LICENSE). It uses Eigen (MPL-2.0), Abseil, METIS and
QDLDL (Apache-2.0), MUMPS (CeCILL-C), PIQP (BSD-2-Clause), DAQP and HiGHS (MIT) and the
`Jet` type of Ceres (BSD-3-Clause). The adapters in `talweg/ceres` link Ceres itself.
Homebrew's build of it contains parts of SuiteSparse under the GPL, which then applies
to your program too. The robots in the pictures have
[licenses of their own](visuals/LICENCES.md).

To cite talweg:

```bibtex
@software{talweg,
  author = {Gallagher, Liam},
  title = {talweg: nonlinear programming, least squares and optimal control},
  version = {0.1.0},
  year = {2026},
  url = {https://github.com/lgallagher0/talweg}
}
```

## How it was made

Talweg was written entirely by Claude Opus 5.6 agents, directed by Liam Gallagher. It
draws heavily on open-source solvers, above all those named at the top, and on the
literature on numerical optimization and optimal control. Tests compare derivatives with
finite differences and linear solvers with a dense reference, and a separate program
checks the answers in the benchmarks.

[docs/internals.md](docs/internals.md) explains how the parts fit together, and
[AGENTS.md](AGENTS.md) how to work on them.
