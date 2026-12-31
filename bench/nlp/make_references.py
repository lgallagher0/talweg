"""Builds references.json from checked results. Run after adding solvers.

  python3 bench/nlp/make_references.py <results.jsonl>...

Every objective comes from a point that passed the independent checker, except
where the source says otherwise. Fields per problem:

  objective     Best known. The lowest checked at 1e-8, or else at 1e-6.
  source        Which solver found it.
  infeasible    True if the problem has no feasible point. See INFEASIBLE.
  sif_solution  The value in the SIF file's comments, if any. Often old.
  published     The lowest objective that two published solvers agree on.
  same_model    False if no published solver reached our objective, so the AMPL
                model probably differs and published counts do not compare.
"""

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE.parent), str(HERE / "cutest")]
import build_problems  # pylint: disable=wrong-import-position
import published  # pylint: disable=wrong-import-position
from common import results  # pylint: disable=wrong-import-position

# Each needs a proof: that every solver fails is not one, and himmelbd and
# lewispol were once listed here by mistake. Taking logarithms makes argauss and
# growth linear in three unknowns, and their first four rows (for argauss, with
# equal steps in t) already contradict each other. `model` is a linear program
# that HiGHS proves infeasible. The last two are infeasible by construction.
INFEASIBLE = ["argauss", "growth", "model", "infball", "infline"]
# Solutions found by hand where solvers fail: himmelbd by eliminating X2, and
# lewispol by trying all integers, since its rows force each variable to be -1, 0
# or 1 and only one choice satisfies the rest. test_checker.py checks both.
BY_HAND = {
    "himmelbd": (0.0, [20.45716529946272, -34.791301007461804]),
    "lewispol": (3.0, [0.0, 0.0, 1.0, -1.0, 0.0, -1.0]),
}


def close(a, b):
  return abs(a - b) <= 1e-4 * max(1.0, abs(a), abs(b))


def sif_solution(problem):
  text = build_problems.read_sif(problem)
  found = re.findall(r"^\*LO SOLTN\s+([-+]?\.?\d[-+.\dDEde]*)", text, re.M)
  # With several, each belongs to a different size.
  return float(found[0].upper().replace("D", "E")) if len(found) == 1 else None


def agreed_minimum(objectives):
  """The lowest value that at least two solvers report."""
  ordered = sorted(objectives)
  for low, high in zip(ordered, ordered[1:]):
    if close(low, high):
      return low
  return None


def main():
  problems = build_problems.load_problems()
  points = {}
  for path in sys.argv[1:]:
    for r in results.read(path):
      if r["checked_status"] == "solved":
        points.setdefault(r["problem"], []).append(r)
  claims = {}
  for r in published.read_all():
    if r["claimed_status"] == "converged" and r["objective"] is not None:
      claims.setdefault(r["problem"], []).append(r["objective"])

  references = {}
  for problem in problems:
    name = problem["name"]
    entry = dict(objective=None, source=None)
    found = points.get(name, [])
    found = [r for r in found if r["solved_1e-8"]] or found
    sif = sif_solution(problem)
    if name in INFEASIBLE:
      if found:
        sys.exit(f"{name} is listed as infeasible but was solved")
      entry["infeasible"] = True
    elif found:
      best = min(found, key=lambda r: r["objective"])
      entry.update(objective=best["objective"], source=best["solver"])
    elif name in BY_HAND:
      entry.update(objective=BY_HAND[name][0], source="by hand")
    elif sif is not None:
      entry.update(objective=sif, source="SIF comment, not checked")
    entry["sif_solution"] = sif
    entry["published"] = agreed_minimum(claims.get(name, []))
    if found:
      entry["same_model"] = any(
          close(r["objective"], value) for r in points[name]
          for value in claims.get(name, []))
    elif name in INFEASIBLE and name in claims:
      entry["same_model"] = False  # The published model has a solution.
    references[name] = entry
  lines = ",\n".join(f'"{k}": {json.dumps(v)}' for k, v in references.items())
  (HERE / "references.json").write_text("{\n" + lines + "\n}\n")
  checked = [e for e in references.values() if e.get("same_model") is not None]
  print(f"{len(checked)} problems with a checked objective, "
        f"{sum(e['same_model'] for e in checked)} agree with a published one")


if __name__ == "__main__":
  main()
