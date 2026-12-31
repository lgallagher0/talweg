# slop

```{include} ../README.md
:start-after: "# slop"
:end-before: "## One problem, three algorithms"
```

[Build slop and run your first example](getting_started.md)

## One problem, three algorithms

```{include} ../README.md
:start-after: "## One problem, three algorithms"
:end-before: "## Examples"
```

## Motion gallery

```{raw} html
<a class="viewer" data-auto href="visuals/index.html#go2_jump"><img src="_static/posters/go2_jump.jpg" width="1280" height="720" alt="Go2 jumping forward with ground reaction forces marked at its feet"></a>
```

The Go2 robot jumps forward 25 cm. Given the contact schedule, slop computes
the joint torques and ground forces that produce the jump.
[Explore the motion gallery](gallery.md).

## What are you solving?

| Problem | Example |
| --- | --- |
| [Nonlinear program](guide/problems.md#nonlinear-programs) | Minimize a polynomial on a sphere with bounds on each variable. |
| [Least squares](guide/problems.md#least-squares) | Fit an exponential curve to noisy measurements with two outliers. |
| [Optimal control](guide/problems.md#optimal-control) | Swing a pendulum upright with a limit on motor torque. |

The [solver guide](guide/methods.md) explains how to choose an algorithm,
check convergence and reuse a solution when the inputs change.

```{toctree}
:hidden:

getting_started
overview
gallery
```

```{toctree}
:hidden:
:caption: Guides

guide/problems
guide/methods
guide/benchmarks
guide/internals
```

```{toctree}
:hidden:
:caption: Project

about
Source on GitHub <https://github.com/lgallagher0/talweg>
```
