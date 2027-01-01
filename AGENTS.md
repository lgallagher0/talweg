# Working on slop

Develop the C++20 library and Python bindings for nonlinear optimization,
least squares and optimal control. Evaluate changes against established
solvers with minimal tuning. Read the relevant sections of
[the design guide](docs/internals.md) first and update them when a design
decision changes.

## Workflow

- Use a separate Git worktree. Choose a self-contained change large enough
  to test and review independently.
- Make routine decisions and record any assumptions in your report. Pause
  for a breaking contract change or a destructive action outside the worktree.
  Verify suggestions and warnings from other agents.
- After three distinct attempts at the same issue, commit a minimal
  reproduction and report the blocker.
- Run `tools/tw check` before review and use `tools/tw land` for the final
  check and fast-forward. Commit before landing.
- Report what changed, test evidence, contract changes and remaining gaps
  in 150 words or fewer.

## Commands

Run `tools/tw` at the root of your worktree. It coordinates builds and
benchmarks across worktrees. Use it for all CMake, Ninja and CTest work.
Allow at least ten minutes for a command waiting on timing or landing locks.
Reserve full builds, full tests and formatting for `check` and the landing check.

| Command | Purpose |
| --- | --- |
| `tools/tw build slop_riccati` | Build a single target. |
| `tools/tw test <regex> [--gtest_filter=...]` | Build and run matching tests. |
| `tools/tw run <target> [args]` | Run an executable and print its output. |
| `tools/tw check` | Format changed files, build and run the development tests. |
| `tools/tw land` | Rebase onto main, verify the tree and fast-forward main. |
| `tools/tw bench <suite> [args]` | Collect release build results on a shared machine. |
| `tools/tw time <suite> [args]` | Measure performance with exclusive access. |
| `tools/tw profile <target> [args]` | Write a flame graph and cost breakdown to `bench/raw/`. |
| `tools/tw hold <command> [args]` | Coordinate a custom command with timing runs. |

The default `dev` preset enables optimization and assertions. Use `-p release`
or `-p asan` for checkpoints and `-p tsan` for multithreaded tests.
Run solver scripts, binaries and loops through `tools/tw hold`, one batch
at a time. Set `SLOP_HANG_SECONDS` for programs that legitimately use no CPU
for longer than five minutes.

When squashing, use `git reset --soft $(git merge-base HEAD main)`. Resetting
directly to a newer main can undo intervening work. The landing check flags
files restored to a version preceding any of the last 30 commits. Use
`tools/tw land --revert` only for an intentional reversal.

## Platform and package checks

Support macOS and Linux on ARM64 and x86-64. Keep platform choices in
`cmake/platform.cmake`, `tools/deps.sh` and the platform section of `tools/tw`.
Use `tools/linux_setup.sh` for Ubuntu. The job pool shares eight compilation
slots on macOS and uses all processors on Linux.

- Apply `SLOP_NATIVE` to the entire build. Mixing instruction sets on x86-64
  can give Eigen objects incompatible alignment.
- After changing CMake or public headers, run `tools/test_package.sh` on a
  release build. This is separate from `tools/tw check`.
- After changing an interface exposed to Python, run
  `tools/tw test python -p python`. Install nanobind 3.1 in
  `~/.cache/slop/venv`. Register settings in `slop/solver/config_visit.h`.
  Keep Python CasADi calls on one thread.

## Source and tests

Use Google C++ style, C++20 and `#pragma once`. The check applies Google
clang-format rules and converts header guards. Keep implementations simple.
Justify each fallback, special case or tuning constant with a named problem.

Place sources in `slop/<module>/`. CMake discovers files automatically.
See `CMakeLists.txt` for module dependencies and
`slop/core/dependencies_test.cc` for external library examples.

- Put `*_test.cc` and `*_test_util.cc` beside the code. Each test file
  produces a target such as `core_version_test`. Keep routine tests short
  enough for the 60-second timeout. Run `*_slow_test.cc` explicitly.
- Use `SeededRandom(seed)` and the distributions in `slop/core/random_test_util.h`
  for reproducible draws across platforms. Try other seeds with
  `SLOP_TEST_SEED=k tools/tw test <regex>`.
- Use `AllowEigenAllocation(false)` from `slop/core/allocation_test_util.h`
  to check allocation-sensitive code.

## Benchmarks

A suite can supply `bench/<suite>.py`, a `bench_<suite>` target or both.
The wrapper builds the target before executing the script. Read
`SLOP_BUILD_DIR`, `SLOP_JOBS` and `SLOP_TIMING` from the environment.
Store raw output under the ignored directory `bench/raw/`.

Always pass `--suite` to suites that accept it, and tune only on suites with
`tune` in the name. Some defaults include problems held back to keep tuning
honest. Do not run or inspect those during development.

Quote only clean runs. The timing wrapper records interference from programs
using more than 30% of a core in `bench/raw/timing_runs.jsonl`. Relative
profiling costs can be useful even on a busy machine.
