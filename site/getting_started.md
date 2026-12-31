# Getting started

## Build and install

```{include} ../README.md
:start-after: "## Build"
:end-before: "## Limits"
```

## A first program

A pendulum hangs at rest and has to stand upright after 4 seconds. Its motor can give a
torque of 5, and holding the pendulum level takes 9.81, so it has to gather speed first.
Among all motions that arrive, the program looks for the one with the smallest integral of
the squared torque.

`````{tab-set}
````{tab-item} C++
:sync: cpp
```{literalinclude} ../examples/pendulum.cc
:language: cpp
```
````
````{tab-item} Python
:sync: python
```{literalinclude} ../examples/python/pendulum.py
:language: python
```
````
`````

The files are [pendulum.cc][cc] and [pendulum.py][py]. The Python program takes its
functions from [CasADi](https://web.casadi.org). To run them from the build folder:

`````{tab-set}
````{tab-item} C++
:sync: cpp
```sh
build/release/examples/example_pendulum
```
````
````{tab-item} Python
:sync: python
```sh
PYTHONPATH=build/release/python python3 examples/python/pendulum.py
```
````
`````

What the program says:

- **`Phase`** holds the motion in continuous time: the rate of the state, the cost per
  second and the limits. `rate` and `torque` are plain functions. In C++, `Autodiff`
  differentiates them, and its first argument is their number of outputs.
- **`goal`** is a last stage without controls. Its state has to be `(π, 0)`: upright and
  at rest.
- **`AddStages`** divides the 4 seconds into 50 intervals with a constant torque each, and
  integrates the motion in two steps of RK4 per interval. The
  [overview](overview.md#optimal-control) has the resulting problem as a formula.
- **`InteriorPoint()`** is the method. It returns a config whose parts can be
  [changed one by one](guide/methods.md#a-method-from-parts).
- **`MakeTrajectory()`** is the guess: the initial state in every stage, and no torque.

## The output

```text
talweg: interior point, 51 stages
  152 variables (52 bounded), 102 equalities, 0 inequalities
iter      objective   primal     dual    compl       mu    shift     step tries
   0   0.000000e+00  3.1e+00  0.0e+00  0.0e+00  1.0e-01        -        -     -
   1   1.516130e+00  2.4e+00  6.6e-01  3.7e+00  1.0e-02        -  2.5e-01     5
   2   2.717530e+00  2.1e+00  7.2e-01  3.2e+00  1.0e-02        -  1.2e-01     6
  ...
  12   1.045690e+01  6.7e-01  6.3e-01  4.5e-01  1.0e-02  7.1e-02  2.0e-01     4
  13   7.114574e+00  6.4e-01  6.6e+00  3.2e-01  1.0e-03  2.4e-02  7.4e-01c    2
  ...
  21   1.275746e+01  1.0e-02  4.5e-02  1.2e-03  3.2e-05        -  1.0e+00     1
  22   1.262931e+01  1.1e-04  6.9e-04  2.7e-05  3.2e-05        -  1.0e+00     1
  23   1.262975e+01  1.2e-08  7.0e-08  1.6e-07  1.8e-07        -  1.0e+00     1
converged after 23 iterations in 0.00408 s
  objective 1.2629753e+01, primal 1.25e-08, dual 6.98e-08, compl 1.62e-07
after 2 s: -1.368 rad
```

The 152 variables are 51 states of two numbers and 50 torques. The 102 equations are the
initial state and the dynamics. Then there is one line per iteration:

| Column | Meaning |
| --- | --- |
| `objective` | The cost. It can rise while the constraints are not yet satisfied, as it does here: standing still costs nothing |
| `primal` | The largest violation of a constraint. It starts at 3.1, because the guess hangs where the goal is to stand |
| `dual` | The size of the gradient of the Lagrangian |
| `compl` | The error in complementarity: a torque is at its limit, or the multiplier of the limit is zero |
| `mu` | The weight of the barrier that keeps the torque inside its limits. It goes to zero |
| `shift` | What was added to the Hessian to make it convex enough; `-` if nothing |
| `step` | The part of the computed step that was taken. A `c` marks a step that was corrected for the curvature of the constraints |
| `tries` | How many points were evaluated to find it |

The solve ends when `primal`, `dual` and `compl` are all below 1e-6
([in detail](guide/methods.md#when-a-solve-ends)). The last iterations take full steps and
the errors fall quickly, which is how a healthy solve ends. Many short steps with a large
`primal`, as in the first ten lines, mean that the guess is far from any solution. An `r`
after the number of an iteration, which does not occur here, marks restoration: the method
leaves the objective aside and only reduces the violation.

After 2 seconds the pendulum is at -1.368 rad. It swings back before it goes up:

```{raw} html
<a class="viewer" href="visuals/index.html#pendulum"><img src="_static/posters/pendulum.jpg" width="1280" height="720" loading="lazy" alt="A pendulum standing upright at the end of its path"></a>
```

## When something goes wrong

**The problem or the config is wrong.** `Solver::Create` checks both. In C++ it returns an
`absl::StatusOr`. The program above uses `->` without looking, which ends it with the
reason. With a lower limit of 5 and an upper limit of -5:

```text
Attempting to fetch value instead of handling error INVALID_ARGUMENT: Stage 0: a lower
bound is above its upper bound
```

`solver.ok()` and `solver.status()` let you handle it. In Python, `Create` raises a
`ValueError` with the same text.

**The solve does not converge.** `Solve` always returns a result, so look at
`result.status` before you use the solution. With a torque of at most 0.2, the pendulum
cannot get up in 4 seconds:

```text
locally infeasible after 36 iterations in 0.0185 s
```

The status is then `kLocallyInfeasible`, and `result.solution` is the last point, not an
answer. [Methods](guide/methods.md#if-a-solve-fails) lists what to try.

## What to try next

- **Another grid.** With 40 intervals instead of 50 the solve takes 61 iterations. This
  guess is far from the solution, and small changes can lead a method on another path. A
  [better guess](guide/problems.md#guesses) helps more than settings do.
- **A weaker motor.** With a torque of at most 3, the cost rises from 12.6 to 14.9.
- **Another method.** `FilterSqp()` in place of `InteriorPoint()` finds the same motion in
  56 iterations. The [overview](overview.md#methods) says which method suits which problem.
- **Another problem.** The [examples][examples] have a nonlinear program, a robust fit,
  model predictive control and an observer of your own.

[cc]: https://github.com/lgallagher0/talweg/blob/main/examples/pendulum.cc
[py]: https://github.com/lgallagher0/talweg/blob/main/examples/python/pendulum.py
[examples]: https://github.com/lgallagher0/talweg/tree/main/examples
