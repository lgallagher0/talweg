#!/usr/bin/env python3
"""Compares solvers on the NLP problems: solve rates, losses and profiles.

  ~/.cache/talweg/venv/bin/python bench/nlp/summary.py ours.jsonl other.jsonl
      [--published Uno-filtersqp filterSQP] [--plot profile.png]

The first file is "ours": losses and pairs are told from its side. Files come
from `tw bench nlp`. Only problems that every solver ran are compared.

Published solvers ran AMPL models and are judged by their own claim, since
their points are gone. With --published, problems whose model differs from ours
are left out.
"""

import argparse
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE), str(HERE / "cutest"),
                str(HERE / "opf")]
import build_problems  # pylint: disable=wrong-import-position
import cases  # pylint: disable=wrong-import-position
import published  # pylint: disable=wrong-import-position
from common import results  # pylint: disable=wrong-import-position

FACTORS = [1, 1.5, 2, 4, 10, math.inf]
METRICS = ["objective", "gradient", "constraints", "jacobian", "hessian"]


def cost(record, metric):
  value = (record["time"] if metric == "time" else
           (record["evaluations"] or {}).get(metric))
  if value is None:
    return None
  # Zero happens when there is nothing to evaluate. A ratio needs a positive
  # number.
  return max(value, 1e-6 if metric == "time" else 1)


def ratios(solvers, names, success, metric):
  """Per solver, its cost over the best cost, on each problem someone solved.
  Infinite where it failed."""
  out = {solver: [] for solver in solvers}
  for name in names:
    costs = {
        solver: cost(records[name], metric) if success[solver][name] else None
        for solver, records in solvers.items()
    }
    known = [c for c in costs.values() if c is not None]
    if known:
      for solver, c in costs.items():
        out[solver].append(math.inf if c is None else c / min(known))
  return out


def table(header, rows):
  rows = [header] + [[str(cell) for cell in row] for row in rows]
  widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
  for row in rows:
    print("  " + "  ".join(
        cell.ljust(w) if i == 0 else cell.rjust(w)
        for i, (cell, w) in enumerate(zip(row, widths))))


def print_rates(solvers, names, success, halves):
  print(f"Solved, of {len(names)} problems")
  rows = []
  for solver, records in solvers.items():
    checked = [records[n] for n in names
               if records[n]["checked_status"] is not None]
    row = [solver, sum(success[solver].values())]
    for half in ("tune", "holdout", "large-tune", "opf-tune"):
      members = [n for n in names if halves[n] == half]
      good = sum(success[solver][n] for n in members)
      row.append(f"{good}/{len(members)}")
    if checked:
      row.append(sum(r["solved_1e-8"] or (r["checked_status"] == "infeasible"
                                          and success[solver][r["problem"]])
                     for r in checked))
      row.append(sum(r["claimed_status"] == "converged" and
                     r["checked_status"] != "solved" for r in checked))
      row.append(sum(r["checked_status"] == "solved" and r["gap"] is not None
                     and r["gap"] > 1e-4 for r in checked))
    else:
      row += ["claims", "-", "-"]
    rows.append(row)
  table(["", "1e-6", "tune", "holdout", "large-tune", "opf-tune", "1e-8",
         "false claims", "worse optimum"], rows)


def print_pairs(solvers, names, success, metrics):
  first, *others = solvers
  for other in others:
    both = [n for n in names if success[first][n] and success[other][n]]
    print(f"\n{first} against {other}, on the {len(both)} both solve")
    rows = []
    for metric in metrics:
      pairs = [(cost(solvers[first][n], metric), cost(solvers[other][n], metric))
               for n in both]
      pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
      if not pairs:
        continue
      mean = math.exp(sum(math.log(a / b) for a, b in pairs) / len(pairs))
      rows.append([metric, sum(a < b for a, b in pairs),
                   sum(a == b for a, b in pairs),
                   sum(a > b for a, b in pairs), f"{mean:.2f}"])
    table(["", "fewer", "same", "more", "geometric mean ratio"], rows)
    for title, x, y in [("Lost", other, first), ("Gained", first, other)]:
      only = [n for n in names if success[x][n] and not success[y][n]]
      print(f"  {title} {len(only)}: {' '.join(only)}")


def print_profile(profile, metric):
  print(f"\nProfile of {metric}: share of problems within a factor of the best")
  rows = []
  for solver, values in profile.items():
    rows.append([solver] + [
        f"{100 * sum(v <= f and v < math.inf for v in values) / len(values):.0f}%"
        for f in FACTORS
    ])
  table([""] + [f"{f:g}x" for f in FACTORS[:-1]] + ["ever"], rows)


def plot(profiles, path):
  import matplotlib  # pylint: disable=import-outside-toplevel
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
  colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00"]
  figure, axes = plt.subplots(1, len(profiles), squeeze=False,
                              figsize=(5.5 * len(profiles), 4))
  for axis, (metric, profile) in zip(axes[0], profiles.items()):
    for i, (solver, values) in enumerate(profile.items()):
      finite = sorted(v for v in values if v < math.inf)
      x = [1.0] + finite + [64.0]
      y = [0.0] + [(k + 1) / len(values) for k in range(len(finite))]
      y.append(y[-1])
      axis.step(x, y, where="post", label=solver, linewidth=1.8,
                color=colors[i % len(colors)],
                linestyle=["-", "--", ":"][i // len(colors) % 3])
    axis.set_xscale("log", base=2)
    axis.set_xlim(1, 64)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel(f"{metric}: factor over the best solver")
    axis.set_ylabel("share of problems solved")
    axis.grid(alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
  axes[0][0].legend(loc="lower right", frameon=False)
  figure.tight_layout()
  figure.savefig(path, dpi=150)
  print(f"\nPlot written to {path}")


def main():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("files", nargs="+")
  parser.add_argument("--published", nargs="*", default=[],
                      choices=list(published.SOLVERS))
  parser.add_argument("--plot", help="write performance profiles to this PNG")
  args = parser.parse_args()

  references = json.loads((HERE / "references.json").read_text())
  halves = {p["name"]: p["half"]
            for p in build_problems.load_problems() + cases.load_problems()}
  infeasible = {n for n, r in references.items() if r.get("infeasible")}
  solvers = {}
  for path in args.files:
    for record in results.read(path):
      solvers.setdefault(record["solver"], {})[record["problem"]] = record
  names = set.intersection(*(set(r) for r in solvers.values()))
  for solver in args.published:
    records = [published.parse(solver, n) for n in names if halves[n] != "extra"]
    solvers[f"published {solver}"] = {r["problem"]: r for r in records}
  if args.published:
    names = {n for n in names if halves[n] != "extra"
             and references[n].get("same_model", True)}
  names = sorted(names)
  success = {
      solver: {n: results.is_success(records[n], infeasible) for n in names}
      for solver, records in solvers.items()
  }

  print_rates(solvers, names, success, halves)
  timed = all(r.get("timed_alone") for records in solvers.values()
              for r in records.values())
  print_pairs(solvers, names, success, METRICS + (["time"] if timed else []))
  profiles = {}
  for metric in ["objective"] + (["time"] if timed else []):
    profiles[metric] = ratios(solvers, names, success, metric)
    print_profile(profiles[metric], metric)
  if args.plot:
    plot(profiles, args.plot)


if __name__ == "__main__":
  main()
