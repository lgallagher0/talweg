# Benchmarks

These results are interim. They were collected while talweg was being developed, and this
version has not been measured as a whole. Most come from problems that we also used for
tuning.

## What counts as solved

A separate program, `bench/common/kkt_checker.h` with one front end per problem type,
recomputes the violation, the gradient of the Lagrangian and the complementarity from
the solution that a solver returns. An answer counts if all three are at most 1e-6, with
the same scaling as [in talweg](methods.md#when-a-solve-ends), whatever the solver says.

All solvers call the same compiled functions, from the same starting points, with the
same limits, on one thread unless stated. A time is compared only on problems that both
solve to the same objective, as the geometric mean of the ratios.

Other solvers are adjusted to this test where they need it:

- IPOPT relaxes every bound by 1e-8 by default, and large multipliers turn that into an
  error above 1e-6. We run it with `strict` settings, without that relaxation, and give
  its defaults beside them.
- FATROP relaxes bounds in the same way and has no option for it, so some of its answers
  miss the test narrowly.
- Aligator gets no second derivatives of the dynamics from our runner.

## General problems

| Problems | `InteriorPoint` | `FilterSqp` | IPOPT, strict | IPOPT, defaults | Uno, SQP |
| --- | --- | --- | --- | --- | --- |
| 223 small problems of CUTEst | 217 | 217 | 215 | not measured | 210 |
| 69 large sparse problems of CUTEst | 60 | 49 | 57 | 48 | 50 |
| 15 AC power flow problems, 118 to 78,484 buses | 15 | 1 of 14 run | 15 | 0 | 3 of 7 run |

These are the halves that we used for tuning. The other halves were chosen by a rule
before any solver ran, and have not been run.

Four of the nine large problems that `InteriorPoint` fails are infeasible or unbounded.
On the others it runs out of time, fails numerically or reaches the iteration limit.
IPOPT solves none of the nine and Uno's SQP three. `FilterSqp` is not competitive on
large problems without stages: nearly all of its time goes into QPs that start from
scratch.

The defaults of IPOPT fail most often because of the relaxed bounds. On the power flow
problems it converges by its own test on 14 of 15.

## Control

| Problems | `InteriorPoint` | IPOPT, strict | FATROP |
| --- | --- | --- | --- |
| 90 small and medium problems | 89 | 90 | 81 |
| 10 quadrotors, legged robots and a humanoid | 10 | 10 | 10 |
| 152 problems in 3 recorded MPC sequences, warm | 152 | 152 | 149 |

The times of this version on these problems have not been measured yet. In earlier runs
FATROP's iterations were cheaper on robots, where our factorizations take longer.

The 90 problems start from one guess each. From 8 guesses that differ by 1e-10,
`InteriorPoint` solves 88 every time, `ProximalAl` 84 and `Ddp` 83.

### Obstacles and contacts

Each problem runs from its own guesses and from seven more around each, which move every
variable by up to 1%. The first number counts answers that are also clear of obstacles,
between the grid points too, or that reach the goal; the second counts all answers that
pass the test.

| Problem | Runs | `InteriorPoint` | `FilterSqp` | `ProximalAl` | `Ddp` | IPOPT | FATROP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `arms_cross` | 24 | 14 / 19 | 14 / 14 | 15 / 20 | 21 / 24 | 17 / 18 | 19 / 20 |
| `arms_cross_safe` | 24 | 8 / 8 | 8 / 8 | 9 / 9 | 18 / 18 | 10 / 10 | 8 / 8 |
| `go2_bar` | 24 | 8 / 13 | 0 / 0 | 0 / 0 | 2 / 2 | 8 / 12 | 8 / 9 |
| `go2_bar_safe` | 24 | 12 / 12 | 0 / 0 | 0 / 0 | 0 / 0 | 13 / 13 | 9 / 9 |
| `g1_arms_crossed` | 24 | 19 / 19 | 8 / 8 | 16 / 16 | 24 / 24 | 20 / 21 | 8 / 8 |
| `cartpole_walls_relaxed` | 15 | 12 / 13 | 3 / 7 | 8 / 12 | 0 / 13 | 13 / 13 | 2 / 13 |
| `cartpole_walls_penalty` | 15 | 9 / 9 | 2 / 3 | 0 / 2 | 0 / 0 | 2 / 7 | 0 / 0 |
| `go2_free_relaxed` | 15 | 6 / 6 | 0 / 0 | 0 / 0 | 0 / 0 | 13 / 13 | 0 / 0 |
| `go2_free_penalty` | 15 | 3 / 3 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 | 0 / 0 |
| `push_t_relaxed` | 15 | 15 / 15 | 0 / 0 | 15 / 15 | 15 / 15 | 15 / 15 | 0 / 0 |
| `push_t_penalty` | 15 | 13 / 13 | 0 / 2 | 0 / 0 | 0 / 0 | 12 / 15 | 0 / 0 |

The arm between shelves and the hopper were not used for tuning and are not in this table.

In the `_relaxed` problems complementarity is relaxed in steps, in the `_penalty` ones a
penalty on it is part of the cost. On Go2 without a contact schedule IPOPT is far ahead
with the first form, 13 runs against 6 of `InteriorPoint`, and neither is reliable with
the second. `InteriorPoint` finds more useful answers on all three penalty problems.

`Ddp` is the most reliable on the arms and on `g1_arms_crossed`. On Go2 it solves 2 of 78
runs. With contacts it solves all of `push_t_relaxed`, stops short of the goal on
`cartpole_walls_relaxed`, and solves no penalty problem. There `ProximalAl` and `Ddp` can
follow the cost to minus infinity, because their iterates may violate the signs that keep
the penalty positive.

### Aligator and acados

Both comparisons are from earlier versions, and this one has not been measured yet:

- `InteriorPoint` took less time than Aligator on 7 of 9 problems and more on an arm and
  on a Van der Pol oscillator with 5,000 stages. On 45 problems like those of Aligator's
  own benchmark, `ProximalAl` solves 45 and `InteriorPoint` 44; Aligator has not been run
  on them.
- acados with one setting for all problems solves 48 of the 55 that it can state,
  `FilterSqp` 53 and `InteriorPoint` 55. It takes less time per iteration than
  `FilterSqp`, and for a single iteration on Go2 as well.

## Least squares

Synthetic bundle adjustments and pose graphs, `LevenbergMarquardt` against Ceres.
These are results of earlier versions; the times of this one have not been measured yet.

Both find the same costs. Ceres is faster on streets of cameras and on pose graphs in
space, we are faster on large rings, where every camera sees most of the points. With
outliers and a robust loss, Ceres is mostly faster, because we take more steps. One
street of 100 cameras with a Huber loss ended as `kNumericalFailure`, with the right
cost.

## Threads

Threads speed up the evaluation of functions, and the elimination of points in bundle
adjustments. An arm whose functions take 82% of the time is 2.55 times as fast with 8
threads, a humanoid step at 33% only 1.33 times. Small stages can get slower: 18% with 2
threads on a pendulum with `Ddp`. These numbers too are from an earlier version.

## Repeating them

`tools/tw bench-deps` builds the other control solvers. Then

```sh
tools/tw bench nlp --solver talweg --suite tune
tools/tw bench nlp --solver ipopt --config strict --suite tune
tools/tw bench ocp --solver talweg --suite all
tools/tw bench hard
tools/tw time ocp_times --suite all,robots
tools/tw time mpc --repeats 3
tools/tw time bundle
```

`bench` counts, and can share the machine. `time` waits until the machine is free and
says if another program disturbed it. The suites are described at the top of each script
in [bench](../bench). `bench/nlp/opf/fetch.sh` downloads the power flow data: PGLib-OPF
v23.07 of the IEEE PES Task Force on Benchmarks for Validation of Emerging Power System
Algorithms ([paper](https://arxiv.org/abs/1908.02788)), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), read unchanged.
