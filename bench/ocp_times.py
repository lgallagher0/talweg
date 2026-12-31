#!/usr/bin/env python3
"""Compares the solvers on control problems: solve rate, iterations and time.

  tw bench ocp_times                          counts, and indicative times
  tw time ocp_times --suite all,robots        with the machine to itself

Runs talweg, IPOPT and both builds of FATROP at 1e-6 through ocp.py, then
compares them on the problems that all of them solve to the same objective.
`fatrop` is CasADi's build with plain kernels; judge FATROP's speed by `native`.

Function time covers the compiled functions, the same for everyone, and storing
their results where the solver wants them. FATROP needs one more copy for that,
into BLASFEO's panels, so its solver time is slightly flattering and its total
slightly harsh: the truth lies between. Ratios are geometric means over problems
of a solver's time over talweg's: above 1, talweg is faster.
"""

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys

BENCH = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
# pylint: disable=wrong-import-position
from common import results

SOLVERS = {"talweg": ["--solver", "talweg"],
           "native": ["--solver", "fatrop_native", "--config", "strict"],
           "fatrop": ["--solver", "fatrop", "--config", "strict"],
           "ipopt": ["--solver", "ipopt", "--config", "strict"]}
SAME_OBJECTIVE = 1e-4


REFERENCES = json.loads((BENCH / "ocp/references.json").read_text())
INFEASIBLE = {n for n, r in REFERENCES.items() if r.get("infeasible")}


def is_success(record):
  return results.is_success(record, INFEASIBLE)


def solver_time(record):
  return record["time"] - (record["evaluation_time"] or 0.0)


def mean_ratio(measure, records, base):
  ratios = [measure(r) / measure(b) for r, b in zip(records, base)]
  return math.exp(sum(map(math.log, ratios)) / len(ratios))


def comparable(records):
  """Whether all solved the problem, to the same objective."""
  if not all(is_success(r) and r["checked_status"] == "solved"
             for r in records):
    return False
  objectives = [r["objective"] for r in records]
  return (max(objectives) - min(objectives)
          <= SAME_OBJECTIVE * max(1.0, abs(objectives[0])))


def print_table(title, runs, names):
  shared = [n for n in names if comparable([run[n] for run in runs.values()])]
  print(f"\n{title}: {len(names)} problems, {len(shared)} solved by all to the "
        "same objective")
  print(f"{'':64}{'time over that of talweg':>26}")
  print(f"{'':8}{'solved':>7}{'iterations':>11}{'functions':>13}{'solver':>12}"
        f"{'per iter.':>13}{'solver':>9}{'per iter.':>10}{'total':>7}")
  for solver, run in runs.items():
    line = f"{solver:8}{sum(is_success(run[n]) for n in names):7}"
    if shared:
      records = [run[n] for n in shared]
      base = [runs["talweg"][n] for n in shared]
      ratio = lambda f: mean_ratio(f, records, base)  # pylint: disable=cell-var-from-loop
      iterations = sum(r["iterations"] for r in records)
      functions = sum(r["evaluation_time"] or 0.0 for r in records)
      seconds = sum(map(solver_time, records))
      line += (f"{iterations:11}{1e3 * functions:10.1f} ms{1e3 * seconds:9.1f} ms"
               f"{1e6 * seconds / max(iterations, 1):10.1f} us"
               f"{ratio(solver_time):9.2f}"
               f"{ratio(lambda r: solver_time(r) / max(r['iterations'], 1)):10.2f}"
               f"{ratio(lambda r: r['time']):7.2f}")
    print(line)


def main():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  parser.add_argument("--suite", default="all", help="comma-separated")
  parser.add_argument("--solvers", default=",".join(SOLVERS),
                      help="talweg has to be one of them")
  timing = os.environ.get("TALWEG_TIMING") == "1"
  parser.add_argument("--repeats", type=int, default=5 if timing else 1)
  parser.add_argument("--fresh", action="store_true",
                      help="no cached runs; always so with `tw time`")
  parser.add_argument("-v", "--verbose", action="store_true",
                      help="also list every problem")
  args = parser.parse_args()
  for suite in args.suite.split(","):
    runs = {}
    for solver in args.solvers.split(","):
      out = BENCH / "raw" / f"ocp-times-{solver}-{suite}.jsonl"
      command = [sys.executable, BENCH / "ocp.py", *SOLVERS[solver], "--suite",
                 suite, "--repeats", str(args.repeats), "--out", out,
                 "--label", solver]
      if timing or args.fresh:
        command.append("--no-cache")
      subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
      runs[solver] = {r["problem"]: r for r in results.read(out)}
    names = list(runs["talweg"])
    if args.verbose:
      print(f"{'':<30}" + "".join(f"{solver:>21}" for solver in runs))
      for name in names:
        print(f"{name:<30}" + "".join(
            f"{run[name]['iterations'] or 0:6} it"
            f"{1e3 * solver_time(run[name]):9.2f} ms"
            if is_success(run[name]) else f"{'failed':>21}"
            for run in runs.values()))
    families = list(dict.fromkeys(runs["talweg"][n]["family"] for n in names))
    for family in families if len(families) > 1 else []:
      print_table(family, runs, [
          n for n in names if runs["talweg"][n]["family"] == family])
    print_table(f"suite {suite}", runs, names)


if __name__ == "__main__":
  main()
