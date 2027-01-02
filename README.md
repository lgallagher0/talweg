# slop

**Shared Library for Optimization Problems**

slop is a composable nonlinear optimization library built for optimal control.
The goal is to combine the flexibility of [Uno](https://github.com/cvanaret/Uno)
with the speed and robustness of a specialized optimal control solver.

## Why slop?

**Compose algorithms.** Choose how to approximate curvature, enforce
constraints and decide whether to accept a step. Start with a preset and
change one decision at a time. You can also
[compare interior point and SQP](docs/methods.md#comparing-presets-in-c)
on the same model with the same convergence tests.

**Exploit the structure of optimal control.** slop keeps the stages of a
trajectory explicit. That lets different algorithms use Riccati recursion
to solve the linear systems that arise at each iteration. You can supply
exact second derivatives of the dynamics and share expensive calculations,
such as forward kinematics, across costs and constraints at each knot.

**Manifold states.** All solver presets support [manifold-valued states](docs/problems.md#manifolds)
in optimal control problems.

**Start with tuned defaults.** We use a [benchmark suite](docs/benchmarks.md)
spanning nonlinear programs, least squares and optimal control to tune
the presets. We check solutions independently and compare running times
on problems where the solvers reach the same objective.

slop is written in C++20 and has Python bindings. Both expose the same
solver settings and results.

[Mathematical formulations](site/overview.md) · [Modeling guide](docs/problems.md) · [Solver options](docs/methods.md)

## One problem, three algorithms

The [swing-up example](examples/swing_up.cc) finds the torques that bring a
pendulum upright in four seconds. The model, starting point and convergence
tests stay the same across all three runs.

```cpp
Solve(slop::presets::InteriorPoint());
Solve(slop::presets::ProximalAl());
Solve(slop::presets::FilterSqp());
```

On the 80-interval grid, all three reached the same cost to four decimal
places (12.6009). In one run, interior point took 16 iterations, proximal
augmented Lagrangian took 70 and SQP took 12. Each SQP iteration includes a
quadratic program. To compare running times, use `result.stats.seconds.total()`.
An [observer](examples/observer.cc) can record progress at each iteration.

## Performance

`InteriorPoint` is on average faster than IPOPT and FATROP on control problems.
It solves 89 of the 90 and IPOPT 88. On
large general problems and power flow it is about even with IPOPT. acados is about two
to three times as fast at one SQP step per control sample, and Ceres is faster on
pose graphs on a sphere.
See [more results](docs/benchmarks.md#how-slop-compares) and the
[paper](docs/slop.pdf).

![Time of IPOPT, FATROP, acados, Aligator and Ceres divided by the time of slop](docs/pictures/ratios.svg)

## Composing an algorithm

The wheel shows six choices in the DDP preset for the pendulum above.
DDP uses Riccati recursion to compute feedback gains. On this grid, SQP
also uses Riccati recursion, inside its [quadratic program](docs/methods.md#step-computation).

![DDP uses an exact Hessian, Riccati recursion, nonlinear rollout, line search, a merit function and an augmented Lagrangian for inequalities](docs/pictures/wheel.svg)

To switch from DDP to iterative LQR, change just the curvature model.

```cpp
auto config = slop::presets::Ddp();
config.curvature = slop::GaussNewton{};
```

[DDP variants](docs/methods.md#ddp-variants) · [How a solve works](docs/internals.md) · [Wheel inspired by Uno](https://github.com/cvanaret/Uno/blob/main/docs/figures/wheel.png)

The optimal control algorithms draw on [FATROP](https://github.com/meco-group/fatrop),
[acados](https://docs.acados.org/) and
[Aligator](https://github.com/Simple-Robotics/aligator).

## C++ and CasADi

[CasADi](https://web.casadi.org/docs/) is a convenient way to define a model
in Python, differentiate it and try different solvers. The
[Python examples](examples/python) pass CasADi functions directly to slop.
In C++, you can [specialize a stage](docs/problems.md#specializing-a-stage)
with custom derivative routines and caches. For continuous models,
choose how often to update the controls independently of how often to
integrate the dynamics. Use [callbacks](docs/methods.md#observers) to
inspect trial steps and, in C++, the subproblem of each step.

## Examples

| Task | Start with | Examples |
| --- | --- | --- |
| Minimize a cost subject to equations and bounds | `NlpBuilder` and `InteriorPoint` | [C++](examples/nlp.cc) · [Python](examples/python/nlp.py) |
| Fit a curve when some measurements are outliers | `AddResidual` and `LevenbergMarquardt` | [C++](examples/robust_fit.cc) · [Python](examples/python/robust_fit.py) |
| Choose a sequence of controls | `OcpProblem` and `InteriorPoint` | [C++](examples/pendulum.cc) · [Python](examples/python/pendulum.py) |
| Swing up a cart-pole or a double pendulum | `Phase` and `InteriorPoint` | [C++](examples/cart_pole.cc) |
| Estimate a drifting bias from noisy readings | `FreeInitialState` and moving horizon estimation | [C++](examples/mhe.cc) · [Python](examples/python/mhe.py) |

[Documentation](https://lgallagher0.github.io/talweg/) · [Examples](examples/README.md) · [Benchmarks](docs/benchmarks.md)

## Build

Use CMake 3.28 or later with GCC 13+ or Clang 18+. The commands below run from
the repository root.

On macOS with Apple silicon, install the build dependencies with Homebrew.

```sh
brew install cmake ninja ccache gcc eigen abseil googletest highs metis ceres-solver
```

On Ubuntu 24.04 (x86-64 or ARM64), run `tools/linux_setup.sh`. It uses `sudo`
to install packages with apt. On both platforms, CMake downloads and builds
additional dependencies in `~/.cache/slop` during configuration.

### C++

```sh
cmake --preset release
cmake --build build/release --target example_pendulum
./build/release/examples/example_pendulum
```

To install the library, build the remaining targets and choose an install prefix.

```sh
cmake --build build/release
cmake --install build/release --prefix "$PWD/build/install"
```

Pass that directory as `CMAKE_PREFIX_PATH` when configuring your application.
The [standalone example](examples/find_package) uses these two CMake commands.

```cmake
find_package(slop REQUIRED)
target_link_libraries(my_program PRIVATE slop::slop)
```

`add_subdirectory` and `FetchContent` are not supported.

Release builds use the local CPU's instruction set. Add `-DSLOP_NATIVE=OFF`
at configuration time to target other CPUs of the same architecture. On x86-64,
compile all code that shares Eigen objects with the same alignment settings.
The imported target propagates the required flags.

### Python

Use Python 3.11 or later. The examples use CasADi to differentiate the model.

```sh
python3 -m venv build/venv
. build/venv/bin/activate
python -m pip install numpy nanobind==3.1.0 casadi
cmake --preset release -DSLOP_PYTHON=ON -DPython_EXECUTABLE="$(command -v python)"
cmake --build build/release --target slop_python slop_python_stubs
export PYTHONPATH="$PWD/build/release/python${PYTHONPATH:+:$PYTHONPATH}"
python examples/python/pendulum.py
```

## Pendulum swing-up

A motor has four seconds to swing a pendulum from rest to an upright stop.
The motor can apply up to 5 units of torque in either direction. We want the
motion that minimizes the integral of squared torque, with a factor of one half.

The [C++ program](examples/pendulum.cc) includes `slop/slop.h`. Its main function
defines the dynamics, sets the final angle and speed, and solves for 50 torques.

```cpp
// A pendulum. The state x is its angle and speed, the control u a torque.
auto rate = [](auto&& x, auto&& u, auto&& dx) {
  dx[0] = x[1];
  dx[1] = u[0] - 9.81 * sin(x[0]);
};
auto torque = [](auto&&, auto&& u, auto&& out) { out[0] = u[0]; };

slop::Phase swing(slop::Euclidean(2), /*num_controls=*/1);
swing.SetRate(slop::Autodiff(2, rate));
swing.AddResidual("torque", slop::Autodiff(1, torque));
swing.SetControlBounds({.lower = -5.0, .upper = 5.0});
slop::StageBuilder goal(slop::Euclidean(2), /*num_controls=*/0);
goal.SetStateBounds(slop::Equal(Eigen::Vector2d(M_PI, 0.0)));

slop::OcpProblem problem(/*initial_state=*/Eigen::Vector2d(0.0, 0.0));
swing.AddStages({.intervals = 50, .duration = 4.0, .steps = 2}, &problem);
problem.AddStage(goal.Build());

auto solver =
    slop::Solver::Create(std::move(problem), slop::presets::InteriorPoint());
solver->AddObserver(std::make_shared<slop::ProgressPrinter>());
auto result = solver->Solve(solver->MakeTrajectory());
```

Each torque lasts 80 milliseconds. The integrator takes two 40 millisecond
steps before the next control change. Inspect `result.status` before using
`result.solution.state(25)`, the angle and angular velocity at two seconds.

## Guides

- [Model a problem](docs/problems.md) with variables, residuals and constraints.
- [Choose a solver](docs/methods.md) and interpret its stopping criteria.
- [Run the examples](examples/README.md) or [compare solvers](docs/benchmarks.md).
- [Trace a solve](docs/internals.md) or [work on the library](AGENTS.md).

## Contributing

Issues and contributions are welcome. [AGENTS.md](AGENTS.md) explains how to
build and test a change.

## License

slop is distributed under the [MIT license](LICENSE). See the
[third-party notices](THIRD_PARTY_NOTICES.md) and [robot model credits](visuals/LICENCES.md).

Dependencies include Eigen (MPL-2.0), Abseil, METIS and QDLDL (Apache-2.0),
MUMPS (CeCILL-C), PIQP (BSD-2-Clause), DAQP and HiGHS (MIT), and Ceres Jet
(BSD-3-Clause). The optional Ceres adapter links to Ceres itself. Check the
licenses of the SuiteSparse components in your Ceres build before distribution.

## Citation

```bibtex
@software{slop,
  author = {Gallagher, Liam},
  title = {slop: Shared Library for Optimization Problems},
  version = {0.1.0},
  year = {2026},
  url = {https://github.com/lgallagher0/talweg}
}
```
