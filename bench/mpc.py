#!/usr/bin/env python3
"""Runs solvers on the recorded sequences as a controller would: member after
member in one process, each from the last answer moved one step earlier.

  tw bench mpc
  tw bench mpc --solvers talweg --option preset=ProximalAl --sequences mpc_arm6
  tw time mpc --repeats 5
  tw bench mpc --one-iteration --option preset=FilterSqp

Every answer gets the independent KKT check of `tw bench ocp`. The table shows
cold starts, where each member starts from its own guess, against warm starts.
Times include whatever a solver does between members, such as setting up again.
Iterations and times leave out member 0, which always starts cold, and members
that failed, which are listed below the row.

What a warm start means:
  talweg   States, controls and all multipliers, in the same solver while the
           structure stays the same.
  ipopt    The same, with warm_start_init_point and the first mu and pushes that
           did best on each sequence (see WARM).
  fatrop   States and controls: its C interface takes no multipliers. The first
           mu and push are chosen in the same way.
  acados   States, controls and all multipliers, in the same solver while the
           structure stays the same. The first QP starts from them too. The
           Hessian is exact and not regularized: the fewest iterations.
  acados_safe   The same with the settings of a cold start, which project the
           Hessian: slower, but it solves the most.

With --one-iteration, talweg and acados solve the first member and then take one
iteration for each: the real-time iteration of acados against our solver with a
limit of one. The table shows what is left of the KKT conditions, and how far the
first control is from the one of a converged solve, relative to its largest entry.
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile

import numpy as np

BENCH = pathlib.Path(__file__).resolve().parent
VENV = pathlib.Path.home() / ".cache/talweg/venv/bin/python"
if sys.prefix == sys.base_prefix and VENV.exists():
  os.execv(VENV, [str(VENV), __file__, *sys.argv[1:]])

# pylint: disable=wrong-import-position
sys.path[:0] = [str(BENCH), str(BENCH / "ocp")]
import nlp
import ocp
import registry
import reintegrate
from common import results

SEQUENCES = ("mpc_arm6", "mpc_quadrotor", "mpc_go2")


def warm_options(family, *start):
  """The first mu and all distances to bounds of a warm start, or for acados
  all its settings for one."""
  if family.startswith("acados"):
    return ["when_warm_" + option for option in start[0].split()]
  mu, push = start
  if family == "fatrop":
    return [f"when_warm_mu_init={mu}", f"when_warm_bound_push={push}"]
  return ["when_warm_warm_start_init_point=yes", f"when_warm_mu_init={mu}",
          *(f"when_warm_warm_start_{name}={push}" for name in (
              "bound_push", "bound_frac", "slack_bound_push",
              "slack_bound_frac", "mult_bound_push"))]


# The best of --search for each sequence: most solved, then fewest iterations.
# talweg has one setting for all.
WARM = {
    ("ipopt", "mpc_arm6"): ("1e-6", "1e-6"),
    ("ipopt", "mpc_quadrotor"): ("1e-5", "1e-4"),
    ("ipopt", "mpc_go2"): ("1e-6", "1e-4"),
    ("fatrop", "mpc_arm6"): ("1e-4", "1e-2"),
    ("fatrop", "mpc_quadrotor"): ("1e-3", "1e-2"),
    ("fatrop", "mpc_go2"): ("1e-3", "1e-2"),
}
WARM |= {("acados", sequence): (
    "hessian=exact regularize=none nlp_solver=feasible_qp globalization=funnel "
    "qp_warm_start=2 warm_start_first_qp=1 warm_start_first_qp_from_nlp=1",)
         for sequence in SEQUENCES}
WARM |= {("acados_safe", sequence): ("",) for sequence in SEQUENCES}
GRID = [(mu, push) for mu in ("1e-1", "1e-2", "1e-3", "1e-4", "1e-5", "1e-6")
        for push in ("1e-2", "1e-4", "1e-6", "1e-8")]
# acados solves a cold start with its tuned settings, and a warm one with these.
ACADOS_GRID = [
    (f"{hessian} {steps} {qp}",)
    for hessian in ("hessian=gauss_newton regularize=none",
                    "hessian=exact regularize=none",
                    "hessian=exact regularize=project",
                    "hessian=exact regularize=mirror")
    for steps in ("nlp_solver=sqp globalization=fixed_step",
                  "nlp_solver=sqp globalization=merit",
                  "nlp_solver=feasible_qp globalization=funnel")
    for qp in ("qp_warm_start=0", "qp_warm_start=1", *(
        f"qp_warm_start={level} warm_start_first_qp=1 "
        "warm_start_first_qp_from_nlp=1" for level in (2, 3)))]
PROGRAMS = {"talweg": "run_mpc_talweg", "ipopt": "run_ocp_ipopt",
            "fatrop": "run_ocp_fatrop",
            "fatrop_native": "run_ocp_fatrop_native",
            "acados": "run_ocp_acados", "acados_safe": "run_ocp_acados"}


def options_of(args, solver, sequence, warm, start):
  family = solver.removesuffix("_native")
  if family == "talweg":
    return [*args.option, f"warm={warm:d}"]
  config = (("acados", "tuned") if family.startswith("acados") else
            (family, "strict"))
  return [*ocp.CONFIGS[config],
          *warm_options(family, *(start or WARM[family, sequence])),
          *args.reference_option, f"warm={warm:d}"]


def run_sequence(args, solver, sequence, warm, seed, scratch, start=None,
                 extra=()):
  """Returns one record per member."""
  members = args.members[sequence]
  options = [*options_of(args, solver, sequence, warm, start), *extra]
  if seed:
    options.append(f"perturb={seed}")
  best = {}
  for _ in range(args.repeats):
    path = pathlib.Path(tempfile.mktemp(dir=scratch))
    command = [args.build / "bench" / PROGRAMS[solver], sequence, path,
               str(args.time_limit), *options]
    done = subprocess.run([str(c) for c in command], capture_output=True,
                          text=True, errors="replace", env=nlp.ENVIRONMENT,
                          timeout=args.time_limit * len(members) + 60)
    if done.returncode != 0:
      sys.exit(f"{solver} on {sequence} failed: {done.stderr[-500:]}")
    for i, member in enumerate(members):
      file = pathlib.Path(f"{path}.{i}")
      header = nlp.read_solution_header(file)
      seconds = float(header["solve_seconds"])
      if member not in best or seconds < best[member][0]:
        best[member] = seconds, file, header
  records = []
  for member in members:
    seconds, file, header = best[member]
    check = json.loads(subprocess.run(
        [args.build / "bench/check_ocp_solution", member, file],
        capture_output=True, text=True, check=True).stdout)
    records.append({
        "problem": member, "solver": solver, "sequence": sequence,
        "warm": warm, "seed": seed, "config": " ".join(options),
        "claimed_status": header["claimed_status"],
        "checked_status": results.judge(header["claimed_status"], check),
        "message": header["message"], "iterations": int(header["iterations"]),
        "time": seconds, "evaluation_time": float(header["evaluation_seconds"]),
        **{key: check[key] for key in ("objective", "violation",
                                       "stationarity", "complementarity")},
        "details": {k.removeprefix("detail_"): float(v)
                    for k, v in header.items() if k.startswith("detail_")},
        "timed_alone": nlp.TIMING})
    if args.one_iteration:
      records[-1]["x"] = reintegrate.read_vector(file, "x")
  return records


def summary(records):
  done = [r for r in records if results.is_success(r, set())]
  if not done:
    return f"0 of {len(records)}"
  # Member 0 has nothing to start from.
  later = [r for r in done if not r["problem"].endswith("@0")] or done
  iterations = [r["iterations"] for r in later]
  times = [1e3 * r["time"] for r in later]
  return (f"{len(done):>4} of {len(records):<4}"
          f"{statistics.mean(iterations):7.1f}{max(iterations):6d}"
          f"{statistics.median(times):10.2f}{max(times):10.2f}")


def search(args, solvers, scratch, pool):
  """Prints how each reference solver does with every warm start in GRID."""
  jobs = [(solver, sequence, start) for solver in solvers
          for sequence in args.sequences.split(",")
          for start in (ACADOS_GRID if solver == "acados" else GRID)]
  runs = pool.map(
      lambda j: run_sequence(args, j[0], j[1], True, 0, scratch, j[2]), jobs)
  for (solver, sequence, start), records in zip(jobs, runs):
    name = start[0] if len(start) == 1 else f"mu {start[0]} push {start[1]}"
    print(f"{sequence:<15}{solver:<14}{summary(records)}  {name}", flush=True)


def one_iteration(args, solvers, scratch, pool):
  """Prints how good one iteration for each member is."""
  sequences = args.sequences.split(",")
  solvers = [s for s in solvers if s == "talweg" or s.startswith("acados")]
  # What the first control should be: our answers to 1e-6, by default settings.
  exact = {s: pool.submit(run_sequence, argparse.Namespace(
      **{**vars(args), "option": []}), "talweg", s, True, 0, scratch)
           for s in sequences}
  runs = {(q, s): pool.submit(run_sequence, args, s, q, True, 0, scratch,
                              extra=("one_iteration=1",))
          for q in sequences for s in solvers}
  # In this thread: it builds CasADi expressions.
  problems = {e.id: e.problem for e in registry.select("mpc")}
  print(f"{'':<29}{'violation':>20}{'stationarity':>20}{'first control':>20}"
        f"{'time (ms)':>18}\n{'sequence':<15}{'solver':<14}"
        + f"{'median':>11}{'max':>9}" * 3 + f"{'median':>10}{'max':>8}")
  for (sequence, solver), run in runs.items():
    records = run.result()
    rows = []
    for i, (r, e) in enumerate(zip(records, exact[sequence].result())):
      ours, best = (reintegrate.first_control(problems[r["problem"]], i, x)
                    for x in (r.pop("x"), e["x"]))
      r["control_error"] = float(
          np.max(np.abs(ours - best)) / np.max(np.abs(best)))
      if i > 0:
        rows.append([r["violation"], r["stationarity"], r["control_error"],
                     1e3 * r["time"]])
    middle, worst = np.median(rows, axis=0), np.max(rows, axis=0)
    print(f"{sequence:<15}{solver:<14}"
          + "".join(f"{m:11.1e}{w:9.1e}" for m, w in zip(middle[:3], worst))
          + f"{middle[3]:10.2f}{worst[3]:8.2f}")
    results.write(args.out.with_name(
        f"mpc-one-{sequence}-{solver}.jsonl"), records)


def main():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  parser.add_argument("--solvers", default="talweg,ipopt,fatrop,fatrop_native,"
                      "acados,acados_safe")
  parser.add_argument("--sequences", default=",".join(SEQUENCES))
  parser.add_argument("--option", action="append", default=[],
                      help="name=value for talweg; repeatable")
  parser.add_argument("--reference-option", action="append", default=[],
                      help="name=value for the other solvers")
  parser.add_argument("--modes", default="cold,warm")
  parser.add_argument("--build", default=nlp.DEFAULT_BUILD, type=pathlib.Path)
  parser.add_argument("--time-limit", type=float, default=20.0,
                      help="seconds per member")
  parser.add_argument("--repeats", type=int, default=1,
                      help="report each member's best time of this many runs")
  parser.add_argument("--starts", type=int, default=1,
                      help="talweg only: this many runs, all but the first with\n"
                      "every initial state moved by about 1e-10")
  parser.add_argument("--jobs", type=int,
                      default=int(os.environ.get("TALWEG_JOBS", "4")))
  parser.add_argument("--search", action="store_true",
                      help="compare warm starts of the reference solvers")
  parser.add_argument("--one-iteration", action="store_true",
                      help="one iteration per member, only talweg and acados")
  parser.add_argument("--out", type=pathlib.Path,
                      default=BENCH / "raw/mpc.jsonl")
  parser.add_argument("-v", "--verbose", action="store_true",
                      help="print every member")
  args = parser.parse_args()
  entries = registry.select("mpc")
  ocp.export_problems(entries, min(args.jobs, 4))
  # Not in the worker threads: this builds CasADi expressions, and CasADi crashes
  # when several threads do.
  args.members = {s: [e.id for e in entries if e.id.startswith(s + "@")]
                  for s in args.sequences.split(",")}
  solvers = [s for s in args.solvers.split(",")
             if (args.build / "bench" / PROGRAMS[s]).exists()]
  if args.search:
    with (tempfile.TemporaryDirectory() as scratch,
          concurrent.futures.ThreadPoolExecutor(args.jobs) as pool):
      search(args, solvers, scratch, pool)
    return
  if args.one_iteration:
    with (tempfile.TemporaryDirectory() as scratch,
          concurrent.futures.ThreadPoolExecutor(args.jobs) as pool):
      args.out.parent.mkdir(parents=True, exist_ok=True)
      one_iteration(args, solvers, scratch, pool)
    return
  jobs = [(solver, sequence, mode == "warm", seed)
          for sequence in args.sequences.split(",") for solver in solvers
          for mode in args.modes.split(",")
          for seed in range(args.starts if solver == "talweg" else 1)]
  with (tempfile.TemporaryDirectory() as scratch,
        concurrent.futures.ThreadPoolExecutor(args.jobs) as pool):
    runs = list(pool.map(lambda j: run_sequence(args, *j, scratch), jobs))
  args.out.parent.mkdir(parents=True, exist_ok=True)
  results.write(args.out, [r for records in runs for r in records])
  print(f"{'':<34}{'solved':>9}{'iterations':>16}{'time (ms)':>20}")
  print(f"{'sequence':<15}{'solver':<14}{'start':<5}{'':9}"
        f"{'mean':>9}{'max':>6}{'median':>10}{'max':>10}")
  for (solver, sequence, warm, seed), records in zip(jobs, runs):
    name = f"{solver}" + (f" #{seed}" if seed else "")
    print(f"{sequence:<15}{name:<14}{'warm' if warm else 'cold':<5}"
          f"{summary(records)}")
    for r in records:
      good = results.is_success(r, set())
      if args.verbose or not good:
        print(f"    {r['problem']:<18}{r['iterations']:>5} it "
              f"{1e3 * r['time']:9.2f} ms  f {r['objective']:.8g}  "
              + ("" if good else f"checked {r['checked_status']}, claimed "
                 f"{r['claimed_status']}, violation {r['violation']:.1e}, "
                 f"stationarity {r['stationarity']:.1e}, complementarity "
                 f"{r['complementarity']:.1e}"))
  print(f"  written to {args.out}")


if __name__ == "__main__":
  main()
