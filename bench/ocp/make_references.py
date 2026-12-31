"""Builds references.json from checked results of any solvers.

  ~/.cache/talweg/venv/bin/python bench/ocp/make_references.py <results.jsonl>...

Problems without a solution in those files keep the reference they have.

Fields per problem:

  objective    Best known: the lowest checked at 1e-6, or the same solution
               checked at 1e-8 if there is one. Problems with the same solutions
               (`same_as`) share it.
  source       Which solver found it, and from which problem if not this one.
  infeasible   True if the problem has no feasible point, by construction. The
               definitions say why.
  published    For another discretization, so it only agrees to a few digits.
               check_definitions.py compares on the published grid.
"""

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import registry  # pylint: disable=wrong-import-position
from common import results  # pylint: disable=wrong-import-position


def main():
  entries = registry.entries()
  points = {}
  for file in sys.argv[1:]:
    for r in results.read(file):
      if r["checked_status"] == "solved":
        name = entries[r["problem"]].problem.same_as or r["problem"]
        points.setdefault(name, []).append(r)

  path = HERE / "references.json"
  old = json.loads(path.read_text()) if path.exists() else {}
  references = {}
  for name, entry in entries.items():
    reference = dict(objective=None, source=None)
    found = points.get(entry.problem.same_as or name, [])
    if not entry.problem.feasible:
      if found:
        sys.exit(f"{name} is listed as infeasible but was solved")
      reference["infeasible"] = True
    elif found:
      lowest = min(r["objective"] for r in found)
      near = lowest + 1e-4 * max(1.0, abs(lowest))
      found = [r for r in found if r["objective"] <= near]
      found = [r for r in found if r["solved_1e-8"]] or found
      best = min(found, key=lambda r: r["objective"])
      source = best["solver"]
      if best["problem"] != name:
        source += f" on {best['problem']}"
      reference.update(objective=best["objective"], source=source)
    elif name in old:
      reference = {k: old[name].get(k) for k in reference}
    if entry.problem.published is not None:
      reference["published"] = entry.problem.published
    references[name] = reference
  lines = ",\n".join(f'"{k}": {json.dumps(v)}' for k, v in references.items())
  path.write_text("{\n" + lines + "\n}\n")
  missing = [k for k, v in references.items()
             if v["objective"] is None and not v.get("infeasible")]
  print(f"{len(references)} problems; no reference: {missing or 'none'}")


if __name__ == "__main__":
  main()
