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

A step is one proposed update to the variables.
Select **DDP**, then **Gauss–Newton**. That one change gives you **iLQR**.
Compare the C++ below the wheel with the iLQR preset.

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
    <label><span id="unit">Variables across all stages</span>
      <input id="size" type="number" min="1" max="10000000" required value="242">
    </label>
  </div>
  <div class="algorithms" role="group" aria-label="Algorithm"></div>
  <div class="solver-choice" hidden>
    <label><span id="solver-label"></span>
      <select id="backend"></select>
    </label>
    <div id="note"></div>
  </div>
  <div aria-live="polite">
    <div id="route"></div>
    <div id="availability"></div>
  </div>
  <div class="key" hidden><span>Selected</span> <span>Available</span> <span>Blocked by settings</span> <span>Blocked by layout</span></div>
  <div class="feedback" hidden>
    <div id="explanation" aria-live="polite"></div>
    <button type="button" id="reset">Reset preset</button>
  </div>
```

```{raw} html
:file: guide/pictures/wheel.svg
```

```{raw} html
  <div class="credit">Inspired by <a href="https://github.com/cvanaret/Uno/blob/main/docs/figures/wheel.png">Uno’s algorithm wheel</a>.</div>
  <pre hidden></pre>
  <details id="rollout-option" open hidden>
    <summary>Advanced settings</summary>
    <div id="rollout-options">
      <label><input type="checkbox" id="gradual"> Close gaps gradually (FDDP)</label>
      <label><input type="checkbox" id="boxes"> Hard control bounds (Box-DDP)</label>
    </div>
    <div id="gap-note"></div>
    <div id="box-note"></div>
  </details>
  <p id="description"></p>
  <small>Compatibility assumes equalities, inequalities and all requested derivatives.
  Box-DDP also needs a given initial state, Euclidean states and no shared parameters.
  Sparse examples omit Schur elimination. A valid configuration can still fail to converge.</small>
</div>
```

[DDP variants](guide/methods.md#ddp-variants) · [Step computation](guide/methods.md#step-computation)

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
