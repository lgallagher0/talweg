# talweg

```{include} ../README.md
:start-after: "# talweg"
:end-before: "Documentation:"
```

```{raw} html
<a class="viewer" data-auto href="visuals/index.html#go2_jump"><img src="_static/posters/go2_jump.jpg" width="1280" height="720" alt="A robot with four legs in the middle of a jump"></a>
```

A jump of 25 cm by a quadruped, planned by talweg with whole-body dynamics and limited
torques. The arrows are the forces of the ground. Six more motions are in the
[gallery](gallery.md). The robot is a Unitree Go2; its model has a
[license of its own](gallery.md#models-and-licenses).

## A small program

A pendulum swings up with a motor that is too weak to lift it directly:

```{literalinclude} ../examples/pendulum.cc
:language: cpp
:start-at: "// A pendulum."
:end-at: "solver->Solve"
:dedent: 2
```

[Getting started](getting_started.md) builds and runs it, in C++ and in Python, and
explains its output.

## Contents

- [Getting started](getting_started.md): build, install, a first program.
- [Overview](overview.md): the problems that talweg solves, as formulas with the calls
  that state them, and which method to start with.
- [Stating problems](guide/problems.md): functions, derivatives, structure, guesses.
- [Methods](guide/methods.md): how to change one, warm starts, when a solve ends, what to
  do when it fails.
- [Benchmarks](guide/benchmarks.md): comparisons with IPOPT, Uno, FATROP, acados,
  Aligator and Ceres.
- [Internals](guide/internals.md): how the solver is built, and why.
- [Gallery](gallery.md): seven motions in 3D.
- [Limits and license](about.md).

```{toctree}
:hidden:

getting_started
overview
```

```{toctree}
:hidden:
:caption: Guide

guide/problems
guide/methods
guide/benchmarks
guide/internals
```

```{toctree}
:hidden:
:caption: More

gallery
about
Source on GitHub <https://github.com/lgallagher0/talweg>
```
