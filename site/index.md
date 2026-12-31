# slop

```{include} ../README.md
:start-after: "# slop"
:end-before: "## One problem, three algorithms"
```

[Build slop and run your first example](getting_started.md)

## One problem, three algorithms

```{include} ../README.md
:start-after: "## One problem, three algorithms"
:end-before: "## Performance"
```

## Composing an algorithm

Start with the pendulum above. Keep Filter SQP selected and change the
problem layout to see how slop solves the quadratic program. Then compare
Filter SQP with DDP on the staged problem.

```{raw} html
<div id="solver-explorer">
  <div class="model" hidden>
    <label>Problem layout
      <select id="layout">
        <option value="ocp">Staged OCP</option>
        <option value="dense">Dense NLP</option>
        <option value="sparse">Sparse NLP</option>
      </select>
    </label>
    <label>Objective
      <select id="cost">
        <option value="ls">Least squares</option>
        <option value="f">Scalar cost</option>
        <option value="both">Scalar + least squares</option>
      </select>
    </label>
    <label>Step variables
      <select id="size"><option>40</option><option selected>242</option><option>600</option></select>
    </label>
  </div>
  <div class="algorithms" role="group" aria-label="Algorithm"></div>
  <div id="rollout-options" hidden>
    <label><input type="checkbox" id="gradual"> Close gaps gradually (FDDP)</label>
    <label><input type="checkbox" id="boxes"> Hard control bounds (Box-DDP)</label>
  </div>
  <div aria-live="polite">
    <div id="route"></div>
    <div id="note"></div>
  </div>
```

```{raw} html
:file: guide/pictures/wheel.svg
```

```{raw} html
  <pre hidden></pre>
  <p id="description"></p>
</div>
```

[DDP variants](guide/methods.md#ddp-variants) · [Step computation](guide/methods.md#step-computation) ·
[Wheel inspired by Uno](https://github.com/cvanaret/Uno/blob/main/docs/figures/wheel.png)

```{dropdown} How a solve works
![How slop computes, applies and accepts a step](guide/pictures/parts.svg)

[Solver architecture](guide/internals.md)
```

```{include} ../README.md
:start-after: "[Wheel inspired by Uno](https://github.com/cvanaret/Uno/blob/main/docs/figures/wheel.png)"
:end-before: "## C++ and CasADi"
```

## Performance

```{include} ../README.md
:start-after: "## Performance"
:end-before: "## Composing an algorithm"
```

## C++ and CasADi

```{include} ../README.md
:start-after: "## C++ and CasADi"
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
