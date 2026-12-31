#!/usr/bin/env python3
"""Runs a solver on a set of problems and has every answer checked.

  tw bench nlp --solver ipopt --config strict --suite dev
  tw bench nlp --solver talweg --suite tune --option a=b
  tw bench nlp --solver talweg --problems hs071,rosenbr
  tw time nlp --solver talweg --suite small --repeats 3
  tw bench nlp --solver talweg --suite tune --starts 8

Suites: dev (40 quick problems), small (all 429), tune and holdout (halves of
small). Problems with 100 to 15000 variables: large-dev (quick), large-tune and
large-holdout; nlp/cutest/make_large_list.py has the selection rule. Power
flow problems with 1000 to 675000 variables: opf-tune and opf-holdout, chosen by
nlp/opf/make_opf_list.py from data that nlp/opf/fetch.sh downloads. Tune on
`tune`, `large-tune` and `opf-tune` only. Our own solver runs on large-holdout
and opf-holdout only with --final, and their results are printed only then.

`--solver x` runs the program run_x, which is called as described in
nlp/solver_args.h.

Each problem gets its own process, and a second process checks the answer.
Prints every failure, and writes one JSON line per problem (format in
common/results.py). Compare such files with bench/nlp/summary.py.

Runs of IPOPT and Uno are cached by version, problem, options and time limit
under ~/.cache/talweg/results. Programs without `--version` always run. Checks
always run again.
"""

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

sys.path[:0] = [str(pathlib.Path(__file__).parent / part)
                for part in (".", "nlp/cutest", "nlp/opf")]
import build_problems  # pylint: disable=wrong-import-position
import cases  # pylint: disable=wrong-import-position
from common import results  # pylint: disable=wrong-import-position

BENCH = pathlib.Path(__file__).parent
CACHE = pathlib.Path(os.path.expanduser("~/.cache/talweg"))
PROBLEM_ROOT = pathlib.Path(
    os.environ.get("TALWEG_CUTEST", CACHE / "cutest")) / "problems"
DEFAULT_BUILD = pathlib.Path(
    os.environ.get("TALWEG_BUILD_DIR", BENCH.parent / "build/release"))
TIMING = os.environ.get("TALWEG_TIMING") == "1"
# Named option sets for solvers that are not ours.
CONFIGS = {
    # IPOPT's own tests are looser than our checker: it relaxes every bound by
    # 1e-8, and scales. This makes it aim for what the checker measures. Its
    # default `tol` of 1e-8 would cost it evaluations that a solver stopping at
    # 1e-6 does not spend, so every solver gets the tolerance being compared.
    ("ipopt", "strict"): [
        "bound_relax_factor=0", "dual_inf_tol=1e-6", "compl_inf_tol=1e-6",
        "constr_viol_tol=1e-6", "tol=1e-6"
    ],
    # For the 1e-8 column. talweg then needs its tolerances at 1e-8 too.
    ("ipopt", "strict8"): [
        "bound_relax_factor=0", "dual_inf_tol=1e-8", "compl_inf_tol=1e-8",
        "constr_viol_tol=1e-8", "tol=1e-8"
    ],
    ("ipopt", "unscaled"): [
        "bound_relax_factor=0", "nlp_scaling_method=none"
    ],
}
EVALUATIONS = ["objective", "gradient", "constraint", "jacobian", "hessian"]
# Threads inside a solver would distort both times and the job limit.
ENVIRONMENT = dict(os.environ, OMP_NUM_THREADS="1",
                   VECLIB_MAXIMUM_THREADS="1")
KILL_GRACE_SECONDS = 5
OPF_TIME_LIMIT = 600.0
# What getrusage counts in: bytes on macOS, kilobytes elsewhere.
RSS_UNIT = 1 if sys.platform == "darwin" else 1024


def load_problems():
  return {p["name"]: p
          for p in build_problems.load_problems() + cases.load_problems()}


def is_hidden(problem):
  return problem["half"].startswith(("large-holdout", "opf-holdout"))


def problem_stamp(name):
  """Text that changes with the problem, or None if it is not on this machine."""
  if name.startswith("opf_"):
    return cases.stamp(name)
  path = PROBLEM_ROOT / name / "stamp"
  return path.read_text() if path.exists() else None


def load_references():
  path = BENCH / "nlp/references.json"
  cutest = json.loads(path.read_text()) if path.exists() else {}
  return cutest | cases.references()


def suite_problems(suite):
  problems = load_problems()
  if suite == "small":
    return [name for name, p in problems.items()
            if p["half"] in ("tune", "holdout")]
  if suite == "large-dev":
    return [name for name, p in problems.items() if p.get("dev")]
  if suite == "dev":
    groups = json.loads((BENCH / "nlp/dev_set.json").read_text())
    return [name for group in groups.values() for name in group]
  return [name for name, p in problems.items() if p["half"] == suite]


def read_solution_header(path):
  """Returns the scalar fields of a solution file."""
  fields = {}
  for line in path.read_text().splitlines():
    key, _, value = line.partition(" ")
    if key not in ("x", "lambda", "z"):
      fields[key] = value
  return fields


def run_solver(args, problem, solution):
  """Runs the solver process. Returns an error status, or None."""
  command = [args.program, problem, str(solution), str(args.time_limit)]
  try:
    process = subprocess.run(command + args.option, env=ENVIRONMENT,
                             capture_output=True, text=True, errors="replace",
                             timeout=args.time_limit + KILL_GRACE_SECONDS)
  except subprocess.TimeoutExpired:
    return "time_limit", "killed"
  if process.returncode != 0 or not solution.exists():
    tail = process.stderr.strip().splitlines()[-1:] or [""]
    return "crashed", f"exit code {process.returncode}: {tail[0][:200]}"
  return None


def solve(args, problem, repeat):
  """Returns (solution path or None, claimed status, message)."""
  key = json.dumps([args.solver, args.version, sorted(args.option),
                    args.time_limit, TIMING, repeat, problem,
                    problem_stamp(problem)])
  name = hashlib.sha256(key.encode()).hexdigest()[:20]
  directory = CACHE / "results" / args.solver if args.cache else args.scratch
  directory.mkdir(parents=True, exist_ok=True)
  solution = directory / f"{problem}-{name}.txt"
  failure = directory / f"{problem}-{name}.error"
  if args.cache:
    if solution.exists():
      return solution, None, None
    if failure.exists():
      return (None, *json.loads(failure.read_text()))
  temporary = pathlib.Path(tempfile.mktemp(dir=directory, prefix=".run-"))
  try:
    error = run_solver(args, problem, temporary)
    if error is not None:
      failure.write_text(json.dumps(error))
      return (None, *error)
    os.replace(temporary, solution)
    return solution, None, None
  finally:
    temporary.unlink(missing_ok=True)


def run_problem(args, references, problem, extra_check=None):
  """Solves and checks one problem. `extra_check` may take the solution's path
  and return more fields for the record."""
  record = dict(problem=problem, solver=args.label, version=args.version,
                config=" ".join(sorted(args.option)))
  best_time, evaluation_time = None, None
  for repeat in range(args.repeats):
    solution, status, message = solve(args, problem, repeat)
    if solution is None:
      break
    fields = read_solution_header(solution)
    seconds = float(fields["solve_seconds"])
    if best_time is None or seconds < best_time:
      best_time = seconds
      evaluation_time = float(fields.get("evaluation_seconds", 0)) or None
  empty = {"objective": None, "violation": None, "stationarity": None,
           "complementarity": None, "multiplier_scale": None,
           "infeasibility_stationarity": None, "kkt_1e-6": False,
           "kkt_1e-8": False}
  check, header = empty, {}
  if solution is not None:
    header = read_solution_header(solution)
    status, message = header["claimed_status"], header["message"]
    process = subprocess.run([args.checker, problem, str(solution)],
                             capture_output=True, text=True, timeout=120)
    if process.returncode == 0:
      check = json.loads(process.stdout)
    else:
      message += f" (check failed: {process.stderr.strip()[-200:]})"
  record.update(claimed_status=status, message=message,
                checked_status=results.judge(status, check))
  record["solved_1e-8"] = check["kkt_1e-8"]
  record["objective"] = check["objective"]
  best = references.get(problem, {}).get("objective")
  record["gap"] = results.gap(check["objective"], best)
  for key in ("violation", "stationarity", "complementarity",
              "multiplier_scale", "infeasibility_stationarity"):
    record[key] = check[key]
  record["iterations"] = int(header["iterations"]) if header else None
  record["evaluations"] = {
      name + ("s" if name == "constraint" else ""):
          int(header[f"{name}_evaluations"]) for name in EVALUATIONS
  } if header else None
  record["time"] = best_time
  record["evaluation_time"] = evaluation_time
  record["details"] = {
      key.removeprefix("detail_"): float(value)
      for key, value in header.items() if key.startswith("detail_")
  }
  if "peak_rss" in header:
    record["memory_mb"] = int(header["peak_rss"]) * RSS_UNIT / 1e6
  record["timed_alone"] = TIMING
  if extra_check is not None and solution is not None:
    record.update(extra_check(solution))
  return record


def add_starts_argument(parser):
  parser.add_argument(
      "--starts", type=int, default=1,
      help="talweg only: also solve from starts moved by about 1e-10, this\n"
      "many in all, and count those that pass. A problem that passes only\n"
      "sometimes is decided by roundoff")


def run_starts(args, pool, run, items):
  """Returns the records of run(args, item) from the given start. With --starts
  they say how many of the starts passed."""
  variants = []
  for seed in range(args.starts):
    variant = copy.copy(args)
    if seed > 0:
      variant.option = args.option + [f"perturb={seed}"]
    variants.append(variant)
  jobs = [(v, item) for item in items for v in variants]
  flat = list(pool.map(lambda job: run(*job), jobs))
  records = flat[::args.starts]
  if args.starts > 1:
    for i, record in enumerate(records):
      record["starts"] = [
          dict(checked_status=r["checked_status"], iterations=r["iterations"])
          for r in flat[i * args.starts:(i + 1) * args.starts]]
  return records


def print_starts(records, references):
  if "starts" not in records[0]:
    return
  infeasible = {n for n, r in references.items() if r.get("infeasible")}
  passed = {}
  for r in records:
    passed[r["problem"]] = sum(
        results.is_success({**r, **start}, infeasible) for start in r["starts"])
  count = len(records[0]["starts"])
  always = sum(n == count for n in passed.values())
  never = [name for name, n in passed.items() if n == 0]
  print(f"  from {count} starts: {always} always correct, {len(never)} never, "
        f"{100 * sum(passed.values()) / count / len(records):.1f}% of runs")
  flips = [f"{name} {n}/{count}" for name, n in passed.items()
           if 0 < n < count]
  if flips:
    print(f"  sometimes: {', '.join(flips)}")
  if never:
    print(f"  never: {', '.join(never)}")


def print_summary(records, references, seconds):
  problems = load_problems()
  infeasible = {n for n, r in references.items() if r.get("infeasible")}
  good = [r for r in records if results.is_success(r, infeasible)]
  strict = [r for r in good
            if r["solved_1e-8"] or r["checked_status"] == "infeasible"]
  print(f"{records[0]['solver']}: {len(good)} of {len(records)} correct at "
        f"1e-6, {len(strict)} at 1e-8, in {seconds:.1f} s")
  for r in records:
    notes = []
    if not results.is_success(r, infeasible):
      notes.append(f"checked {r['checked_status']}, claimed "
                   f"{r['claimed_status']} ({r['message']})")
      if r["violation"] is not None:
        notes.append(f"violation {r['violation']:.1e}")
        if r["stationarity"] is not None:
          notes.append(f"stationarity {r['stationarity']:.1e}")
          notes.append(f"complementarity {r['complementarity']:.1e}")
    elif r["gap"] is not None and r["gap"] > 1e-4 and (
        r["checked_status"] == "solved"):
      notes.append(f"worse local solution, gap {r['gap']:.1e}")
    if notes and problems[r["problem"]].get("wrong_hessian"):
      notes.append("the SIF file's Hessian is wrong")
    if notes:
      print(f"  {r['problem']:<14} {', '.join(notes)}")


def parse_args():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  parser.add_argument("--solver", required=True, help="ipopt, uno or talweg")
  parser.add_argument("--program", help="default: run_<solver>, as built")
  parser.add_argument("--config", help="a named option set, e.g. strict")
  parser.add_argument("--build", default=DEFAULT_BUILD, type=pathlib.Path)
  parser.add_argument("--label", help="name in the results; default: solver-config")
  parser.add_argument("--suite", default="dev",
                      choices=["dev", "small", "tune", "holdout", "large-dev",
                               "large-tune", "large-holdout", "opf-tune",
                               "opf-holdout"])
  parser.add_argument("--final", action="store_true",
                      help="allow talweg on the large and opf hold-out halves:\n"
                      "once, at a release")
  parser.add_argument("--problems", help="comma-separated names")
  parser.add_argument("--option", action="append", default=[],
                      help="name=value, passed to the solver; repeatable")
  parser.add_argument("--time-limit", type=float,
                      help="seconds; default 20, or 60 for large problems, or\n"
                      "for opf, see OPF_TIME_LIMIT")
  parser.add_argument("--jobs", type=int,
                      default=int(os.environ.get("TALWEG_JOBS", "4")))
  parser.add_argument("--repeats", type=int, default=1,
                      help="report the best time of this many runs")
  add_starts_argument(parser)
  parser.add_argument("--out", type=pathlib.Path,
                      help="default: bench/raw/nlp-<label>-<suite>.jsonl")
  parser.add_argument("--no-cache", dest="cache", action="store_false")
  args = parser.parse_args()
  if args.starts > 1 and args.solver != "talweg":
    parser.error("--starts is only for talweg")
  is_large = args.suite.startswith("large") or "large_" in (args.problems or "")
  is_opf = args.suite.startswith("opf") or "opf_" in (args.problems or "")
  args.time_limit = args.time_limit or (
      OPF_TIME_LIMIT if is_opf else 60.0 if is_large else 20.0)
  if is_opf:
    args.jobs = 1  # The largest need gigabytes.
  args.program = str(args.program or args.build / f"bench/run_{args.solver}")
  args.checker = str(args.build / "bench/check_solution")
  if args.config:
    if (args.solver, args.config) not in CONFIGS:
      parser.error(f"unknown config; known: {sorted(CONFIGS)}")
    args.option = CONFIGS[args.solver, args.config] + args.option
  args.label = args.label or "-".join(
      filter(None, [args.solver, args.config]))
  args.out = args.out or (BENCH / "raw" / f"nlp-{args.label}-{args.suite}.jsonl")
  for path in (args.program, args.checker):
    if not os.access(path, os.X_OK):
      parser.error(f"{path} does not exist; build it first")
  version = subprocess.run([args.program, "--version"], capture_output=True,
                           text=True)
  args.version = version.stdout.strip() if version.returncode == 0 else ""
  if not args.version:
    args.version = "unversioned"
    args.cache = False
  return args


def main():
  args = parse_args()
  names = args.problems.split(",") if args.problems else suite_problems(
      args.suite)
  problems = load_problems()
  hidden = [n for n in names if n in problems and is_hidden(problems[n])]
  if hidden and args.solver == "talweg" and not args.final:
    sys.exit("The hold-out half is saved for one run at a release (--final).")
  unknown = [n for n in names if problem_stamp(n) is None]
  if unknown:
    sys.exit(f"Not on this machine: {' '.join(unknown[:5])}. Run "
             "bench/nlp/cutest/build_problems.py or bench/nlp/opf/fetch.sh.")
  references = load_references()
  start = time.monotonic()
  # Without a cache, solutions go to a private directory: other worktrees may
  # be running the same problems with their own build.
  with (tempfile.TemporaryDirectory() as scratch,
        concurrent.futures.ThreadPoolExecutor(args.jobs) as pool):
    args.scratch = pathlib.Path(scratch)
    records = run_starts(
        args, pool, lambda a, name: run_problem(a, references, name), names)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  results.write(args.out, records)
  if not hidden or args.final:
    print_summary(records, references, time.monotonic() - start)
    print_starts(records, references)
  print(f"  written to {args.out}")


if __name__ == "__main__":
  main()
