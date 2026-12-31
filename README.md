# slop

**Shared Library for Optimization Problems**

slop is a C++20 library with Python bindings for developing and using
nonlinear optimization algorithms, with particular support for optimal control.

## Why slop?

You can experiment with an optimization algorithm and still use a linear
solver specialized for optimal control. For example, switching from differential
dynamic programming (DDP) to iterative LQR changes how the algorithm approximates
curvature. The dynamics, constraint handling and Riccati solver stay the same.

```cpp
auto config = slop::presets::Ddp();
config.curvature = slop::GaussNewton{};  // iterative LQR
```

Like [Uno](https://github.com/cvanaret/Uno), slop lets you compose an algorithm
from interchangeable parts. Its support for optimal control draws on
[FATROP](https://github.com/meco-group/fatrop), [acados](https://acados.org/)
and [Aligator](https://github.com/Simple-Robotics/aligator).

Each green box represents a choice in the solver configuration. For example,
`FilterSqp` and `FunnelSqp` compute the same kind of step but use different
rules to accept or reject it.

![Solver components, with step computation, application and acceptance arranged from left to right](docs/pictures/parts.svg)

## One problem, three algorithms

The [swing-up example](examples/swing_up.cc) finds the torques that swing
a pendulum upright and bring it to rest. Each call uses the same dynamics, torque limits and
initial guess.

```cpp
Solve(slop::presets::InteriorPoint());
Solve(slop::presets::ProximalAl());
Solve(slop::presets::FilterSqp());
```

The model preserves the order of the stages and the equations connecting
them. An interior-point method can use Riccati recursion to solve its linear
systems, just as a control-specific method like DDP can. For a fixed number
of states and controls per stage, the cost of this recursion grows linearly
with the horizon.

See [the solver guide](docs/methods.md) for other presets and
[the benchmarks](docs/benchmarks.md) for comparisons with IPOPT.

## Examples

| Task | Start with | Examples |
| --- | --- | --- |
| Minimize a cost subject to equations and bounds | `NlpBuilder` and `InteriorPoint` | [C++](examples/nlp.cc) · [Python](examples/python/nlp.py) |
| Fit a curve when some measurements are outliers | `AddResidual` and `LevenbergMarquardt` | [C++](examples/robust_fit.cc) · [Python](examples/python/robust_fit.py) |
| Choose a sequence of controls | `OcpProblem` and `InteriorPoint` | [C++](examples/pendulum.cc) · [Python](examples/python/pendulum.py) |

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
