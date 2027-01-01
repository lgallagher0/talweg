# Running benchmarks

Use `tools/tw bench` to count solutions and `tools/tw time` to measure
performance. Run both from the repository root. The scripts write raw results
to `bench/raw/`. Record the commit, CPU, compiler, options and problem set
with any results you publish.

## How slop compares

- `InteriorPoint` solves about as many general problems and power flows as IPOPT, in
  about the same time on large ones, with up to twice the memory on power flow.
- On control problems it is faster than FATROP and IPOPT on average. On the Mac it
  solves 88 of 90 small and medium ones, FATROP 80 and IPOPT 90. On Linux the counts
  are 89, 81 and 88.
- acados is faster at one SQP step per control sample, Ceres on pose graphs on a sphere.
- `FilterSqp` solves 9 of 29 power flows and 107 of 350 runs with contact and obstacles.
  Use `InteriorPoint` there. It solves 29 and 248, IPOPT 28 and 253.

![Time of IPOPT, FATROP, acados, Aligator and Ceres divided by the time of slop](pictures/ratios.svg)

![Median time of slop, acados and FATROP on three robots](pictures/mpc.svg)

## Reference results

These counts are from December 30 and 31, 2026, on a Mac with Apple silicon.
The tuning problems were used to choose the presets. The held-back problems
were run once, afterwards. Except for one small CUTEst problem, the held-back
nonlinear and power flow problems had not been used before. Earlier versions
of slop ran on the held-back control problems during development. The results
of `FilterSqp`, `FunnelSqp` and `Ddp` predate the current restoration in SQP
and the current treatment of states with equal bounds in DDP.

| Suite | slop InteriorPoint, tuning | IPOPT, tuning | slop InteriorPoint, held back | IPOPT, held back |
| --- | ---: | ---: | ---: | ---: |
| Small CUTEst | 218 of 223 | 215 of 223 | 193 of 206 | 190 of 206 |
| Large sparse CUTEst | 60 of 69 | 57 of 69 | 44 of 54 | 46 of 54 |
| AC power flow | 15 of 15 | 15 of 15 | 14 of 14 | 13 of 14 |
| Small and medium control | 65 of 65 | 65 of 65 | 23 of 25 | 25 of 25 |
| Robot control | 7 of 7 | 7 of 7 | 3 of 3 | 3 of 3 |
| Contact and obstacles, runs | 190 of 256 | 185 of 256 | 58 of 94 | 68 of 94 |
| Three recorded MPC sequences with warm starts | 152 of 152 | 152 of 152 | | |

IPOPT uses strict bounds. Each column counts solutions that passed the
independent checks [described below](#compare-results).

The times in the graphs are from an AWS c7a.4xlarge with an AMD EPYC 9R14, compiled
with GCC 13.3 for that processor, on one thread. The first graph shows geometric
means over problems where both solvers reached the same objective, or over all
samples for one step. Control problems include both halves. General problems and
power flow are from the tuning half. [results.json](pictures/results.json) has the numbers and
[results.py](pictures/results.py) draws them.

- On small CUTEst problems the ratio is mostly IPOPT's fixed cost per solve. The
  medians are 2.5 ms and 0.24 ms.
- The second graph uses `InteriorPoint` and acados with exact Hessians. Medians
  cover the solved samples.
- For cold starts, acados uses the best of 48 settings on the tuning problems.
  Eighteen of the 90 small and medium problems have free parameters, which it does not support.
- For one step, acados uses exact Hessians on the arm and quadruped and projected ones
  on the quadrotor. Its first control is as accurate as that of `FilterSqp` on the arm,
  less accurate on the quadrotor and more accurate on the quadruped.
- FATROP's warm start gets no multipliers, because its C interface takes none.
- IPOPT comes from the CasADi 3.8.2 package, linked to the same OpenBLAS as slop.
- Aligator gets no second derivatives of the dynamics from our runner. It
  solved 43 of 45 problems. InteriorPoint and ProximalAl solved all. On those
  43 its cost was lower than InteriorPoint's on 23 and higher on 8, and lower
  than ProximalAl's on 11 and higher on 6.
- Ceres is Ubuntu's package, which was not compiled for this processor. Its rows
  compare the time until the cost is within `1e-9` of the best.

## Choose a suite

| Suite | Question | How to run it |
| --- | --- | --- |
| [NIST](../bench/least_squares.py) | Does the fit recover the certified parameters? | `tools/tw bench least_squares` |
| [Nonlinear programs](../bench/nlp.py) | Which solutions satisfy the optimality conditions? | `tools/tw bench nlp --solver slop --suite dev` |
| [Optimal control](../bench/ocp.py) | Does the trajectory remain accurate on a finer grid? | `tools/tw bench ocp --solver slop --suite dev` |
| [Contact and obstacles](../bench/hard.py) | How sensitive is the solution to the initial path? | `tools/tw bench hard --suite hard_tune` |
| [Repeated solves](../bench/mpc.py) | How long does a controller spend replanning? | `tools/tw time mpc --repeats 3` |
| [Bundle adjustment](../bench/bundle.py) | How does the structured solve compare with Ceres? | `tools/tw time bundle` |

Start with the small `dev` suites. Select options on `tune`, `large-tune`,
`opf-tune`, `robots_tune`, `proxddp_tune` and `hard_tune`, and reserve the other
halves for the final comparison. Always pass `--suite` to the scripts that have
it. `small`, `all` and `hard` contain both halves, and `ocp_times` and `hard` run
`all` and `hard` by default. The large nonlinear and power flow
holdouts require `--final` for slop. Control suites split by physical system
so variants of one system stay together. Run `robots` separately from `all`.

## Prepare the data

On Ubuntu, `tools/linux_setup.sh --bench` installs additional benchmark
dependencies. Use [the CUTEst build script](../bench/nlp/cutest/build_problems.py)
on a machine with SIFDecode to prepare the nonlinear test problems.
[The power flow downloader](../bench/nlp/opf/fetch.sh) fetches PGLib-OPF
v23.07 from the IEEE PES Task Force on Benchmarks for Validation of Emerging
Power System Algorithms. See the [dataset credits](../THIRD_PARTY_NOTICES.md#pglib-opf)
for attribution and license details.

Control benchmarks compile functions exported from CasADi. The first run
also prepares the selected models. The robot models come from a 131 MB package:
`~/.cache/slop/venv/bin/pip install --no-deps example-robot-data==6.0.0`.
Run `tools/tw bench-deps` to build the additional control solvers, or
`tools/tw bench-deps --acados` for acados.

## Compare results

The control commands below include the held-back problems, so run them only for
a final comparison.

```sh
tools/tw bench nlp --solver slop --suite tune
tools/tw bench nlp --solver ipopt --config strict --suite tune
tools/tw bench ocp --solver slop --suite all
tools/tw time ocp_times --suite all,robots
```

The strict IPOPT configuration disables bound relaxation. Use identical
initial points and time limits across solvers. To study sensitivity to the
initial guess, add `--starts 8` to the NLP or control command.

For each nonlinear or control problem, a separate process reevaluates the
objective, constraints and derivatives using the returned variables and
multipliers. The [checker](../bench/common/kkt_checker.h) requires primal,
scaled stationarity and scaled complementarity errors at most `1e-6`.
It also caps unscaled stationarity at 1 and complementarity at `1e-4`.
An error above `1e-3`, the square root of the tolerance, has to be small
relative to the objective's gradient or to the multipliers of the constraints
that depend on that variable. Large multipliers elsewhere do not excuse it.
These are benchmark thresholds. The [solver defaults](methods.md#residuals)
use a tighter stationarity cap.

Read the [result fields](../bench/common/results.py) together. A feasible
point can have a large gradient. Two stationary points can have different
costs. The objective gap is the difference from the reference value divided
by the larger of 1 and the absolute reference value.

For control models, [reintegration](../bench/ocp/reintegrate.py) repeats the
simulation with 20 substeps per original step. Compare the error over one
step with the accumulated error over the full trajectory. A large accumulated
error can justify a finer grid even when the discrete problem converges.

The NIST suite fits 27 models from two initial estimates each. It independently
checks the sum of squared errors and the fitted coefficients against NIST's
certified values.

## Interpret timings

Use clean runs from `bench/raw/timing_runs.jsonl`. The
[control timing report](../bench/ocp_times.py) compares problems for which
all solvers reached matching objectives. It reports geometric means of each
solver's time divided by slop's time. A ratio of 2 means the other solver
took twice as long on that subset. Report the number of problems in the
subset alongside the overall solve counts.

For bundle adjustment, compare the seconds until each solver is within `1e-9`
of the best cost that either found. Their stopping tests differ, so the total
times do not measure the same work.
