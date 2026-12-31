# Running benchmarks

Use `tools/tw bench` to count solutions and `tools/tw time` to measure
performance. Run both from the repository root. The scripts write raw results
to `bench/raw/`. Record the commit, CPU, compiler, options and problem set
with any results you publish.

## Reference results

These counts come from development runs on several revisions. The nonlinear
problems were used for tuning. Use the counts to put a new run in context.
They do not measure performance on unseen problems or a single release.

| Suite | Problems | slop InteriorPoint | IPOPT with strict bounds |
| --- | ---: | ---: | ---: |
| Small CUTEst | 223 | 217 | 215 |
| Large sparse CUTEst | 69 | 60 | 57 |
| AC power flow | 15 | 15 | 15 |
| Small and medium control | 90 | 89 | 90 |
| Robot control | 10 | 10 | 10 |
| Three recorded MPC sequences with warm starts | 152 | 152 | 152 |

Each solver column counts solutions that passed the independent checks
[described below](#compare-results).

## Choose a suite

| Suite | Question | How to run it |
| --- | --- | --- |
| [NIST](../bench/least_squares.py) | Does the fit recover the certified parameters? | `tools/tw bench least_squares` |
| [Nonlinear programs](../bench/nlp.py) | Which solutions satisfy the optimality conditions? | `tools/tw bench nlp --solver slop --suite dev` |
| [Optimal control](../bench/ocp.py) | Does the trajectory remain accurate on a finer grid? | `tools/tw bench ocp --solver slop --suite dev` |
| [Contact and obstacles](../bench/hard.py) | How sensitive is the solution to the initial path? | `tools/tw bench hard` |
| [Repeated solves](../bench/mpc.py) | How long does a controller spend replanning? | `tools/tw time mpc --repeats 3` |
| [Bundle adjustment](../bench/bundle.py) | How does the structured solve compare with Ceres? | `tools/tw time bundle` |

Start with the small `dev` suites. Use `tune` to select options and reserve
`holdout` for the final comparison. The large nonlinear and power flow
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
also prepares the selected models. Run `tools/tw bench-deps` to build the
additional control solvers, or `tools/tw bench-deps --acados` for acados.

## Compare results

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
