#!/usr/bin/env python3
"""Runs a solver on control problems and has every answer checked.

  tw bench ocp --solver ipopt --config strict --suite dev
  tw bench ocp --solver fatrop_native --suite all   (after tw bench-deps)
  tw bench ocp --solver acados --config default   (after tw bench-deps --acados)
  tw bench ocp --solver talweg --problems pendulum,arm6 --option a=b
  tw bench ocp --solver talweg --suite tune --starts 8

Suites: dev (10 quick problems), all, tune and holdout (parts of all, split by
physical system), or a family: classics, swingup, obstacles, arms, stress,
long. Tune on `tune` only. Robots are larger, up to 59 states and 41 controls,
take minutes to export the first time, and are in none of these: robots,
robots_tune and robots_holdout, or quadrotor, quadruped, humanoid. Nor is mpc:
recorded sequences of related problems, mpc_arm6@0, @1 and so on, each solved
from a cold start (see ocp/problems/mpc.py). Nor is free:
copies of 14 problems without their inequalities, for plain DDP. Nor is proxddp,
with proxddp_tune and proxddp_holdout (the UR10): problems like those that the
authors of Aligator compare solvers on (see ocp/problems/proxddp.py). The
weighted score gives every family the same weight, and every system within a
family.

`--solver x` runs the program run_ocp_x, called as described in
nlp/solver_args.h. Solution files use the order in
ocp/flat_ocp.h.

Problems are exported from CasADi and compiled first, if they changed. The rest
works like nlp.py: one process per solve, cached runs of other solvers, an
independent KKT check, one JSON line per problem. Two fields are added, from
simulating the controls on a fine grid: step_error and rollout_error (see
ocp/reintegrate.py).

Needs CasADi, so it restarts itself in ~/.cache/talweg/venv.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import threading
import time

BENCH = pathlib.Path(__file__).resolve().parent
VENV = pathlib.Path.home() / ".cache/talweg/venv/bin/python"
if sys.prefix == sys.base_prefix and VENV.exists():
  os.execv(VENV, [str(VENV), __file__, *sys.argv[1:]])

# pylint: disable=wrong-import-position
sys.path[:0] = [str(BENCH), str(BENCH / "ocp")]
import nlp
import export
import model
import registry
import reintegrate
from common import results

# Above this, a solution of the discrete problem is not one of the real system.
COARSE_STEP = 1e-3
REFERENCES = BENCH / "ocp/references.json"
# As in nlp.py: ask each solver for the tolerance being compared. IPOPT allows
# 3000 iterations by default and FATROP 1000, so FATROP gets 3000 too.
#
# FATROP relaxes every bound by 1e-8 and has no option for it, so with active
# bounds its answers miss 1e-8. `exact` cancels that in our runner. It is a
# separate row, because FATROP then fails where an equality puts a state exactly
# on its bound. At 1e-6 use `strict`; at 1e-8 show both.
CONFIGS = {
    ("ipopt", "strict"): nlp.CONFIGS["ipopt", "strict"],
    ("ipopt", "strict8"): nlp.CONFIGS["ipopt", "strict8"],
    ("fatrop", "strict"): [
        "tolerance=1e-6", "constr_viol_tol=1e-6", "compl_inf_tol=1e-6",
        "max_iter=3000"],
    ("fatrop", "exact"): [
        "tolerance=1e-6", "constr_viol_tol=1e-6", "compl_inf_tol=1e-6",
        "max_iter=3000", "undo_bound_relaxation=1"],
    ("fatrop", "exact8"): [
        "tolerance=1e-8", "constr_viol_tol=1e-8", "compl_inf_tol=1e-8",
        "max_iter=3000", "undo_bound_relaxation=1"],
    ("fatrop", "strict8"): [
        "tolerance=1e-8", "constr_viol_tol=1e-8", "compl_inf_tol=1e-8",
        "max_iter=3000"],
}
# acados with the defaults of its Python interface, but our tolerances and limit
# of iterations. It has no free parameters, so it fails on the problems with some.
CONFIGS["acados", "default"] = [
    "tol_stat=1e-6", "tol_eq=1e-6", "tol_ineq=1e-6", "tol_comp=1e-6",
    "max_iter=3000"]
# The best single setting of 48 on tune and robots_tune. Its plain SQP
# stops at the first QP without a feasible point.
CONFIGS["acados", "tuned"] = [
    *CONFIGS["acados", "default"], "hessian=exact", "regularize=project",
    "nlp_solver=feasible_qp", "globalization=funnel", "qp_iter_max=200",
    "qp_warm_start=1"]
# FATROP comes twice: CasADi's, whose BLASFEO has no kernels for this processor,
# and the same version built for it by `tools/tw bench-deps`. Only the time of
# the second one is comparable.
CONFIGS |= {("fatrop_native", config): options
            for (solver, config), options in CONFIGS.items()
            if solver == "fatrop"}


def load_references():
  return json.loads(REFERENCES.read_text()) if REFERENCES.exists() else {}


def export_problems(entries, jobs):
  """Exports in another process, so that solves see finished libraries."""
  process = subprocess.run(
      [sys.executable, str(BENCH / "ocp/export.py"),
       ",".join(e.id for e in entries), "--jobs", str(jobs)],
      capture_output=True, text=True)
  if process.returncode != 0:
    sys.exit(process.stderr[-2000:] or process.stdout)


# CasADi crashes when several threads use it, even on expressions of their own.
CASADI = threading.Lock()


def run(args, references, entry):
  def simulate(solution):
    with CASADI:
      return simulate_alone(solution)

  def simulate_alone(solution):
    problem = entry.problem
    if isinstance(problem, model.Staged):
      instance = int(entry.id.partition("@")[2] or 0)
      flat = reintegrate.read_vector(solution, "x")
      return reintegrate.staged_errors(problem, instance, flat)
    lifted = problem.nx if entry.scheme == "lifted_midpoint" else 0
    flat = reintegrate.read_vector(solution, "x")
    return reintegrate.errors(problem, lifted, flat)

  record = nlp.run_problem(args, references, entry.id, simulate)
  record["family"] = entry.problem.family
  record["library"] = entry.library
  record["system"] = entry.system
  record["half"] = entry.half
  return record


def print_sequences(records, infeasible):
  """One line per series of related problems, such as mpc_arm6@0, @1, ..."""
  series = {}
  for r in records:
    if "@" in r["problem"]:
      series.setdefault(r["library"], []).append(r)
  for name, members in series.items():
    done = [r for r in members if results.is_success(r, infeasible)]
    line = f"  {name:<16}{len(done):>4} of {len(members)} solved"
    if done:
      iterations = [r["iterations"] for r in done]
      times = [1e3 * r["time"] for r in done]
      line += (f", iterations {statistics.mean(iterations):.1f} on average, "
               f"{max(iterations)} at most, time {statistics.median(times):.2f} "
               f"ms median, {max(times):.2f} ms at most")
    print(line)


def print_summary(records, references, seconds, verbose):
  infeasible = {n for n, r in references.items() if r.get("infeasible")}
  good = [r for r in records if results.is_success(r, infeasible)]
  strict = [r for r in good
            if r["solved_1e-8"] or r["checked_status"] == "infeasible"]
  print(f"{records[0]['solver']}: {len(good)} of {len(records)} correct at "
        f"1e-6, {len(strict)} at 1e-8, in {seconds:.1f} s")
  solved = {r["problem"]: r in good for r in records}
  halves = []
  for half in ("tune", "holdout"):
    part = {r["problem"]: solved[r["problem"]] for r in records
            if r["half"] == half}
    if part:
      halves.append(f"{half} {sum(part.values())} of {len(part)}")
  print(f"  {', '.join(halves)}. Score weighted by family "
        f"{100 * registry.score(solved):.1f}%")
  coarse = [r for r in good if r["checked_status"] == "solved"
            and (r.get("step_error") or 0) > COARSE_STEP]
  if coarse:
    print(f"  {len(coarse)} of the solved problems have steps too coarse for "
          f"their dynamics (step error above {COARSE_STEP:g}): valid tests of "
          "a solver, not usable motions")
  print_sequences(records, infeasible)
  for r in records:
    success = results.is_success(r, infeasible)
    worse = success and r["gap"] is not None and r["gap"] > 1e-4 and (
        r["checked_status"] == "solved")
    if success and not worse and not verbose:
      continue
    show = lambda key: "-" if r.get(key) is None else f"{r[key]:.1e}"
    line = f"  {r['problem']:<30}{r['iterations'] or 0:>5} it"
    if r["time"] is not None:
      line += f" {1e3 * r['time']:9.2f} ms"
      line += f" ({1e3 * (r['evaluation_time'] or 0):.2f} in functions)"
    if r["objective"] is not None:
      line += f"  f {r['objective']:.8g}"
    if success:
      line += f"  step {show('step_error')} rollout {show('rollout_error')}"
    else:
      line += (f"  checked {r['checked_status']}, claimed "
               f"{r['claimed_status']} ({r['message']}), violation "
               f"{show('violation')}, stationarity {show('stationarity')}, "
               f"complementarity {show('complementarity')}")
    if worse:
      line += f"  WORSE local solution, gap {r['gap']:.1e}"
    print(line)


def runner_digest(solver):
  """Changes with our side of a solver's program, so that fixing it there
  cannot leave old cached results in place."""
  digest = hashlib.sha256()
  names = [f"run_ocp_{solver.removesuffix('_native')}.cc", "flat_ocp.cc",
           "flat_ocp.h", "compiled_ocp.cc", "compiled_ocp.h", "sequence.cc",
           "sequence.h"]
  if solver.endswith("_native"):
    names.append("../../tools/bench_deps.sh")  # Holds versions and flags.
  if solver == "acados":
    names.append("../../tools/acados_deps.sh")
  for name in names:
    path = BENCH / "ocp" / name
    digest.update(path.read_bytes() if path.exists() else b"")
  return digest.hexdigest()[:8]


def parse_args():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  parser.add_argument("--solver", required=True, help="ipopt, fatrop, fatrop_native, acados or talweg")
  parser.add_argument("--program", help="default: run_ocp_<solver>, as built")
  parser.add_argument("--config", help="a named option set, e.g. strict")
  parser.add_argument("--build", default=nlp.DEFAULT_BUILD, type=pathlib.Path)
  parser.add_argument("--label",
                      help="name in the results; default: solver-config")
  parser.add_argument("--suite", default="dev")
  parser.add_argument("--problems", help="comma-separated ids")
  parser.add_argument("--option", action="append", default=[],
                      help="name=value, passed to the solver; repeatable")
  parser.add_argument("--time-limit", type=float, default=60.0)
  parser.add_argument("--jobs", type=int,
                      default=int(os.environ.get("TALWEG_JOBS", "4")))
  parser.add_argument("--repeats", type=int, default=1,
                      help="report the best time of this many runs")
  nlp.add_starts_argument(parser)
  parser.add_argument("--out", type=pathlib.Path,
                      help="default: bench/raw/ocp-<label>-<suite>.jsonl")
  parser.add_argument("--no-cache", dest="cache", action="store_false")
  parser.add_argument("-v", "--verbose", action="store_true",
                      help="print successes too")
  args = parser.parse_args()
  if args.starts > 1 and args.solver != "talweg":
    parser.error("--starts is only for talweg")
  args.program = str(
      args.program or args.build / f"bench/run_ocp_{args.solver}")
  args.checker = str(args.build / "bench/check_ocp_solution")
  if args.config:
    if (args.solver, args.config) not in CONFIGS:
      parser.error(f"unknown config; known: {sorted(CONFIGS)}")
    args.option = CONFIGS[args.solver, args.config] + args.option
  args.label = args.label or "-".join(filter(None, [args.solver, args.config]))
  suite = "some" if args.problems else args.suite
  args.out = args.out or BENCH / "raw" / f"ocp-{args.label}-{suite}.jsonl"
  for path in (args.program, args.checker):
    if not os.access(path, os.X_OK):
      parser.error(f"{path} does not exist; build it first")
  version = subprocess.run([args.program, "--version"], capture_output=True,
                           text=True)
  args.version = version.stdout.strip() if version.returncode == 0 else ""
  if not args.version:
    args.version = "unversioned"
    args.cache = False
  args.version += f" runner {runner_digest(args.solver)}"
  return args


def main():
  args = parse_args()
  entries = registry.select(args.problems or args.suite)
  export_problems(entries, min(args.jobs, 4))
  nlp.PROBLEM_ROOT = export.OUT
  references = load_references()
  start = time.monotonic()
  with (tempfile.TemporaryDirectory() as scratch,
        concurrent.futures.ThreadPoolExecutor(args.jobs) as pool):
    args.scratch = pathlib.Path(scratch)
    records = nlp.run_starts(
        args, pool, lambda a, e: run(a, references, e), entries)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  results.write(args.out, records)
  print_summary(records, references, time.monotonic() - start, args.verbose)
  nlp.print_starts(records, references)
  print(f"  written to {args.out}")


if __name__ == "__main__":
  main()
