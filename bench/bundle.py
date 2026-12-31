#!/usr/bin/env python3
"""Compares talweg with Ceres on bundle adjustment and pose graphs.

  tw bench bundle                          small and medium, without outliers
  tw bench bundle --kind robust            5% outliers, Huber and Cauchy
  tw bench bundle --kind constrained       with constraints Ceres cannot express
  tw bench bundle --kind bent              the same, but against the data: hard
  tw bench bundle --size small,medium,large --seeds 3
  tw bench bundle --size 10 --threads 8    200 cameras on a street, 100 around

Problems are synthetic, made in talweg/ceres/synthetic_test_util.cc, and both
solvers run the same ceres::CostFunction objects, with the same number of
threads. Columns:

- cost: talweg's final cost relative to Ceres's, minus 1. Negative is better.
- steps: tried until within 1e-6 of the best cost that either found. Fairer than
  the total, since the two stop on different tests. "-" if never.
- tries: steps tried until the end.
- seconds: solve time. Leaves out Solver::Create and Ceres's preprocessing.
- ms/step: solve time per tried step. Only `tw time` gives reliable times.

Constrained problems are solved twice, with equalities in the augmented
Lagrangian and exactly, and the two are compared with each other.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys

BENCH = pathlib.Path(__file__).resolve().parent
RAW = BENCH / "raw"


def steps_to(run, target):
  for attempts, cost in run["trace"]:
    if cost <= target:
      return str(attempts)
  return "-"


def per_step(run):
  return 1e3 * run["seconds"] / max(1, run["attempts"])


def evaluation(run):
  return 1e3 * run["evaluation_seconds"] / max(1, run["attempts"])


def compare(name, ceres, talweg):
  best = min(ceres["cost"], talweg["cost"])
  target = best + 1e-6 * abs(best)
  print(f"{name:32} {ceres['cost']:12.6g} "
        f"{talweg['cost'] / ceres['cost'] - 1:9.1e} "
        f"{steps_to(ceres, target):>6} {steps_to(talweg, target):>6} "
        f"{ceres['attempts']:>6} {talweg['attempts']:>6} "
        f"{ceres['seconds']:8.3f} {talweg['seconds']:8.3f} "
        f"{per_step(ceres):8.2f} {per_step(talweg):8.2f} "
        f"{evaluation(ceres):8.2f} {evaluation(talweg):8.2f} "
        f"  {talweg['status']}")


def compare_constrained(name, relaxed, exact):
  print(f"{name:32} {relaxed['cost']:12.6g} "
        f"{exact['cost'] / relaxed['cost'] - 1:9.1e} "
        f"{relaxed['violation']:9.1e} {exact['violation']:9.1e} "
        f"{relaxed['attempts']:>6} {exact['attempts']:>6} "
        f"{per_step(relaxed):8.2f} {per_step(exact):8.2f} "
        f"  {relaxed['status']}, {exact['status']}")


def main():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--size", default="small,medium")
  parser.add_argument("--kind", default="plain",
                      choices=["plain", "robust", "constrained", "bent"])
  parser.add_argument("--seeds", type=int, default=1)
  parser.add_argument("--threads", type=int, default=1)
  args = parser.parse_args()
  program = pathlib.Path(os.environ["TALWEG_BUILD_DIR"]) / "bench/bench_bundle"
  if not program.exists():
    sys.exit("needs Ceres, which CMake did not find")
  if os.environ.get("TALWEG_TIMING") != "1":
    print("Times are indicative: other programs are running.")
  if args.kind in ("constrained", "bent"):
    print(f"{'':32} {'cost':>12} {'exact':>9} {'violation':>19} "
          f"{'steps':>13} {'ms/step':>17}")
    print(f"{'':32} {'(AL)':>12} {'vs AL':>9} {'AL':>9} {'exact':>9} "
          f"{'AL':>6} {'exact':>6} {'AL':>8} {'exact':>8}")
  else:
    print(f"{'':32} {'cost':>12} {'cost':>9} {'steps':>13} {'tries':>13} "
          f"{'seconds':>17} {'ms/step':>17} "
          f"{'of it, evaluation':>17}")
    print(f"{'':32} {'(Ceres)':>12} {'ours':>9} {'Ceres':>6} {'ours':>6} "
          f"{'Ceres':>6} {'ours':>6} {'Ceres':>8} {'ours':>8} "
          f"{'Ceres':>8} {'ours':>8} {'Ceres':>8} {'ours':>8}")
  RAW.mkdir(exist_ok=True)
  env = dict(os.environ, GLOG_minloglevel="3")
  for size in args.size.split(","):
    waiting = {}
    raw = RAW / f"bundle-{args.kind}-{size}-t{args.threads}.jsonl"
    with (raw.open("w") as out,
          subprocess.Popen([program, size, str(args.seeds), args.kind,
                            str(args.threads)],
                           stdout=subprocess.PIPE, text=True, env=env) as p):
      for line in p.stdout:
        out.write(line)
        run = json.loads(line)
        first = waiting.pop(run["problem"], None)
        if first is None:
          waiting[run["problem"]] = run
        elif args.kind in ("constrained", "bent"):
          compare_constrained(run["problem"], first, run)
        else:
          compare(run["problem"], first, run)
    if p.returncode != 0:
      sys.exit(p.returncode)


if __name__ == "__main__":
  main()
