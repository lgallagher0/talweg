#!/usr/bin/env python3
"""Runs six solvers on control problems that are hard by nature, and counts from
how many starts each finds a checked answer.

  tw bench hard
  tw bench hard --problems arm_shelf,push_box_relaxed --solvers IPOPT,Ddp
  tw bench hard --suite hard_tune --starts 1 -v

Problems: ocp/problems/collision.py and contact.py. Tune on hard_tune only.

Starts. The first is the problem's own guess. The others move every variable of
it, but not the initial state, by up to --size (1 + |value|), 0.01 by default,
with the same numbers for every solver. `tw bench ocp --starts` moves by 1e-10,
which asks about roundoff instead. Ddp only uses the controls of a guess.

Contact problems have several cases (initial states) instead of several guesses.
Each is solved from its own guess, and case 0 from all starts. A _relaxed one is
a sequence of solves with tighter and tighter products, each from the last
answer, in one process; its last member counts, after a failure too.

Success is a KKT point at 1e-6 by the independent checker. For contact it also
needs true products of at most 1e-6 at every step, and the second number counts
those that are feasible with products of at most 1e-5, optimal or not. That is
the gate of arXiv 2608.11731, whose other conditions we do not know in full.
For collision, "clear" counts those that also stay clear between nodes and for all
pairs of bodies, up to 5 mm, by Pinocchio and Coal (ocp/check_motion.py). An answer
that is not has jumped through an obstacle from one node to the next: right for
the discrete problem, useless for a robot.
For Push Box, Push T, Cart Transport and the cart-pole, "there" counts answers that
end within 0.05 of the goal in every state. The goal is only a cost, and not
touching the object at all can be a KKT point.
"best" counts answers within 1% of the lowest one that any solver found for the
same case.
"""

import argparse
import collections
import concurrent.futures
import hashlib
import inspect
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading

BENCH = pathlib.Path(__file__).resolve().parent
VENV = pathlib.Path.home() / ".cache/talweg/venv/bin/python"
if sys.prefix == sys.base_prefix and VENV.exists():
  os.execv(VENV, [str(VENV), __file__, *sys.argv[1:]])

# pylint: disable=wrong-import-position
sys.path[:0] = [str(BENCH), str(BENCH / "ocp")]
import numpy as np

import check_motion
import export
import nlp
import ocp
import registry
import reintegrate
from common import results
from problems import collision, contact

PRESETS = ("InteriorPoint", "FilterSqp", "ProximalAl", "Ddp")
SOLVERS = (*PRESETS, "IPOPT", "FATROP")
# For the later members of a _relaxed sequence, whose answer is close.
WARM = {
    "IPOPT": ["when_warm_warm_start_init_point=yes", "when_warm_mu_init=1e-4",
              *(f"when_warm_warm_start_{name}=1e-4" for name in (
                  "bound_push", "bound_frac", "slack_bound_push",
                  "slack_bound_frac", "mult_bound_push"))],
    "FATROP": ["when_warm_mu_init=1e-4", "when_warm_bound_push=1e-4"],
}
LEVELS = len(contact.LEVELS)
CASADI = threading.Lock()
CACHE = nlp.CACHE / "results/hard"


def command_of(args, solver, sequence):
  """The program and the options of a solver."""
  if solver in PRESETS:
    name = "run_mpc_talweg" if sequence else "run_ocp_talweg"
    return args.build / "bench" / name, [f"preset={solver}"]
  name = {"IPOPT": "ipopt", "FATROP": "fatrop_native"}[solver]
  return (args.build / f"bench/run_ocp_{name}",
          ocp.CONFIGS[name, "strict"] + (WARM[solver] if sequence else []))


def digest(path, known={}):
  if path not in known:
    known[path] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
  return known[path]


def judge(args, member, solution, form):
  """The checker's view of one answer, and the true products."""
  if not solution.exists():
    return dict(claimed_status="time_limit", checked_status="failed",
                message="no answer", iterations=None, time=None,
                violation=None, objective=None, stationarity=None)
  header = nlp.read_solution_header(solution)
  done = subprocess.run([args.build / "bench/check_ocp_solution", member,
                         solution], capture_output=True, text=True)
  if done.returncode != 0:
    return dict(claimed_status=header["claimed_status"],
                checked_status="failed", message=done.stderr[-200:],
                iterations=int(header["iterations"]), time=None,
                violation=None, objective=None, stationarity=None)
  check = json.loads(done.stdout)
  record = dict(
      claimed_status=header["claimed_status"], message=header["message"],
      checked_status=results.judge(header["claimed_status"], check),
      iterations=int(header["iterations"]),
      time=float(header["solve_seconds"]),
      **{k: check[k] for k in ("objective", "violation", "stationarity",
                               "complementarity", "multiplier_scale")})
  if form is not None:
    with CASADI:
      flat = np.asarray(reintegrate.read_vector(solution, "x"), float)
      products, below = form.products(flat)
    record["products"] = float(np.max(products))
    record["below_zero"] = float(np.max(below))
    if form.end is None:  # Then the goal is zero.
      record["end"] = float(np.max(np.abs(flat[-form.nx:])))
  name = member.partition("@")[0]
  if name in collision.SCENES and record["checked_status"] == "solved":
    with CASADI:
      problem = args.entries[member].problem
      states, dt = reintegrate.staged_states(
          problem, int(member.partition("@")[2]),
          reintegrate.read_vector(solution, "x"))
      record["distances"] = {
          k: v if isinstance(v, str) else float(v)
          for k, v in check_motion.motion(name).check(states, dt).items()}
  return record


def solve(args, job):
  """One start of one problem by one solver."""
  solver, problem, seed = job
  library, _, instance = problem.partition("@")
  sequence = library.endswith("_relaxed")
  form = args.contact.get(library.rpartition("_")[0])
  program, options = command_of(args, solver, sequence)
  target, limit = problem, args.time_limit
  members = [problem]
  if sequence:
    first = LEVELS * int(instance)
    members = [f"{library}@{first + i}" for i in range(LEVELS)]
    target, limit = library, args.time_limit / 3
    options = [*options, f"first={first}", f"count={LEVELS}", "shift=0"]
  if seed:
    options = [*options, f"perturb={seed}", f"perturb_size={args.size}"]
  key = hashlib.sha256(json.dumps([
      digest(program), digest(args.build / "bench/check_ocp_solution"),
      inspect.getsource(judge), inspect.getsource(solve), target, options, limit,
      [(nlp.PROBLEM_ROOT / library / "stamp").read_text()]]).encode())
  stored = CACHE / f"{key.hexdigest()[:24]}.json"
  if args.cache and stored.exists():
    return json.loads(stored.read_text())
  with tempfile.TemporaryDirectory(dir=args.scratch) as folder:
    path = pathlib.Path(folder) / "out"
    crashed = None
    try:
      done = subprocess.run(
          [str(c) for c in (program, target, path, limit, *options)],
          capture_output=True, text=True, errors="replace",
          env=nlp.ENVIRONMENT, timeout=limit * len(members) + 5)
      if done.returncode != 0:
        crashed = f"exit {done.returncode}: {done.stderr.strip()[-200:]}"
    except subprocess.TimeoutExpired:
      pass
    steps = []
    for i, member in enumerate(members):
      file = pathlib.Path(f"{path}.{i}") if sequence else path
      steps.append(judge(args, member, file, form))
      if crashed and not file.exists():
        steps[-1].update(claimed_status="crashed", message=crashed)
  record = dict(steps[-1], problem=problem, solver=solver, seed=seed,
                system=args.entries[members[0]].system,
                half=args.entries[members[0]].half,
                config=" ".join(options))
  if sequence:
    record["levels"] = steps
    # A solve that never came is a failure of the one where time ran out.
    record["iterations"] = sum(s["iterations"] or 0 for s in steps)
  record["solved"] = record["checked_status"] == "solved" and (
      form is None or record["products"] <= 1e-6)
  record["gate"] = form is not None and record["violation"] is not None and (
      record["violation"] <= 1e-6 and record["products"] <= 1e-5)
  CACHE.mkdir(parents=True, exist_ok=True)
  temporary = pathlib.Path(tempfile.mktemp(dir=CACHE))
  temporary.write_text(json.dumps(record))
  temporary.replace(stored)
  return record


def reason(record):
  """How a run failed, in a few words."""
  if record["checked_status"] == "solved":
    return "products left"
  claimed = record["claimed_status"]
  if record["checked_status"] == "infeasible":
    return "stuck infeasible"
  if claimed == "acceptable":  # By its own word less exact than asked.
    return "acceptable only"
  if claimed == "converged":
    return "converged, check fails"
  words = {"time_limit": "time", "max_iterations": "iterations",
           "infeasible": "gave up infeasible", "failed": "breakdown"}
  end = ", feasible" if record["checked_status"] == "feasible" else ""
  return words.get(claimed, claimed) + end


def print_table(records, args):
  print("\nChecked answers / runs, and the most common failure. For contact: "
        "optimal with products <= 1e-6,\nthen feasible with products <= 1e-5.")
  groups = {}
  for r in records:
    name = r["problem"]
    if "products" in r or name.partition("@")[0].endswith(
        ("_relaxed", "_penalty")):
      library = name.partition("@")[0]
      if r["seed"] == 0:
        groups.setdefault((library, "cases"), []).append(r)
      if name.endswith("@0"):
        groups.setdefault((library, "starts of @0"), []).append(r)
    else:
      groups.setdefault((name, "starts"), []).append(r)
  lowest = {}
  for r in records:
    if r["solved"]:
      lowest[r["problem"]] = min(r["objective"],
                                 lowest.get(r["problem"], np.inf))
  for (name, what), part in groups.items():
    if args.starts == 1 and what == "starts of @0":
      continue
    print(f"\n{name}, {what} ({part[0]['half']})")
    for solver in args.solvers:
      runs = [r for r in part if r["solver"] == solver]
      if not runs:
        continue
      good = [r for r in runs if r["solved"]]
      line = f"  {solver:<14}{len(good):>3}/{len(runs)}"
      if good and "distances" in good[0]:
        clear = sum(min(r["distances"][k] for k in ("nodes", "between",
                                                    "others")) >= -5e-3
                    for r in good)
        line += f"  clear {clear}/{len(runs)}"
      if what != "starts":
        line += f"  {sum(r['gate'] for r in runs):>3}/{len(runs)}"
        if any("end" in r for r in runs):
          there = sum(r["end"] <= 0.05 for r in good)
          line += f"  there {there}/{len(runs)}"
      if good:
        values = [r["objective"] for r in good]
        its = sorted(r["iterations"] for r in good)
        line += (f"  it {its[len(its) // 2]:>4}  f {min(values):.4g}"
                 f"..{max(values):.4g}")
        near = sum(r["objective"] <= lowest[r["problem"]] + 0.01 * max(
            1e-3, abs(lowest[r["problem"]])) for r in good)
        line += f"  best {near}"
        distances = [r["distances"] for r in good if "distances" in r]
      bad = collections.Counter(reason(r) for r in runs if not r["solved"])
      if bad:
        line += "  | " + ", ".join(f"{k} {n}" for k, n in bad.most_common(2))
      print(line)
      if good and distances and args.verbose:
        least = {k: min(d[k] for d in distances)
                 for k in ("nodes", "between", "others")}
        print("      least distance, mm: " + ", ".join(
            f"{k} {1e3 * v:.3f}" for k, v in least.items())
              + " " + min(distances, key=lambda d: d["others"])["other_pair"])


def main():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  parser.add_argument("--suite", default="hard")
  parser.add_argument("--problems", help="comma-separated, with or without @i")
  parser.add_argument("--solvers", default=",".join(SOLVERS))
  parser.add_argument("--starts", type=int, default=8)
  parser.add_argument("--cases", type=int, default=8)
  parser.add_argument("--size", type=float, default=1e-2)
  parser.add_argument("--time-limit", type=float, default=30.0,
                      help="seconds; a member of a sequence gets a third")
  parser.add_argument("--build", default=nlp.DEFAULT_BUILD, type=pathlib.Path)
  parser.add_argument("--no-cache", dest="cache", action="store_false")
  parser.add_argument("--jobs", type=int,
                      default=int(os.environ.get("TALWEG_JOBS", "4")))
  parser.add_argument("-v", "--verbose", action="store_true")
  parser.add_argument("--show", nargs="+", type=pathlib.Path,
                      help="only print the table of these results")
  args = parser.parse_args()
  args.solvers = args.solvers.split(",")
  if args.show:
    print_table([r for file in args.show for r in results.read(file)], args)
    return
  entries = registry.select(args.problems or args.suite)
  args.entries = {**registry.entries(), **{e.id: e for e in entries}}
  ocp.export_problems(entries, min(args.jobs, 4))
  nlp.PROBLEM_ROOT = export.OUT
  args.contact = {make().name: make() for make in contact.PROBLEMS}
  units = {}
  for e in entries:
    library, _, instance = e.id.partition("@")
    if library.endswith("_relaxed"):
      instance = int(instance) // LEVELS
      if int(instance) < args.cases:
        units[f"{library}@{instance}"] = True
    elif library.endswith("_penalty"):
      if int(instance) < args.cases:
        units[e.id] = True
    else:
      units[e.id] = False
  jobs = [(solver, unit, seed) for unit, cases in units.items()
          for solver in args.solvers for seed in range(args.starts)
          if seed == 0 or not cases or unit.endswith("@0")]
  with (tempfile.TemporaryDirectory() as scratch,
        concurrent.futures.ThreadPoolExecutor(args.jobs) as pool):
    args.scratch = scratch
    records = list(pool.map(lambda job: solve(args, job), jobs))
  out = BENCH / "raw/hard.jsonl"
  out.parent.mkdir(parents=True, exist_ok=True)
  results.write(out, records)
  if args.verbose:
    show = lambda v: "-" if v is None else f"{v:.2g}"
    for r in records:
      print(f"  {r['solver']:<14}{r['problem']:<26}{r['seed']:>2} "
            f"{r['iterations'] or 0:>5} it {show(r['time']):>8} s  "
            f"f {show(r['objective'])}  {r['checked_status']}/"
            f"{r['claimed_status']}  violation {show(r['violation'])}"
            f"  products {show(r.get('products'))}  end {show(r.get('end'))}")
  print_table(records, args)
  print(f"\n  written to {out}")


if __name__ == "__main__":
  main()
