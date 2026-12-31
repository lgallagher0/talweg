#!/usr/bin/env python3
"""Shows that the checker rejects wrong answers on real problems.

  tw build -p release bench_nlp && bench/nlp/test_checker.py

Takes IPOPT's verified solutions of the development set and damages each in
several ways. Every damaged copy must fail at 1e-6. Damage that would change
nothing, such as negating multipliers that are all zero, is skipped. Also checks
that the solutions found by hand are feasible.
"""

import json
import pathlib
import subprocess
import sys
import tempfile

BENCH = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(BENCH / "nlp"))
import make_references  # pylint: disable=wrong-import-position
import nlp  # pylint: disable=wrong-import-position

BUILD = nlp.DEFAULT_BUILD / "bench"
OPTIONS = nlp.CONFIGS["ipopt", "strict"]
# Here only fixed variables have a nonzero z, which the checker ignores.
Z_IGNORED = ["catena"]


def read(path):
  fields = {}
  for line in path.read_text().splitlines():
    key, _, value = line.partition(" ")
    fields[key] = value
  for key in ("x", "lambda", "z"):
    fields[key] = [float(v) for v in fields[key].split()[1:]]
  return fields


def write(path, fields):
  lines = []
  for key, value in fields.items():
    if isinstance(value, list):
      value = " ".join([str(len(value))] + [repr(v) for v in value])
    lines.append(f"{key} {value}")
  path.write_text("\n".join(lines) + "\n")


def check(problem, path):
  out = subprocess.run([BUILD / "check_solution", problem, path],
                       capture_output=True, text=True, check=True).stdout
  return json.loads(out)


def damaged_copies(s):
  """Yields (kind, copy). Copies always claim to have converged."""
  big = lambda values: max(map(abs, values), default=0.0) > 1e-3
  yield "x moved by 1e-2", dict(s, x=[v + 1e-2 for v in s["x"]])
  yield "x is NaN", dict(s, x=[float("nan")] + s["x"][1:])
  if big(s["lambda"]):
    yield "lambda negated", dict(s, **{"lambda": [-v for v in s["lambda"]]})
    yield "lambda zeroed", dict(s, **{"lambda": [0.0] * len(s["lambda"])})
  if big(s["z"]):
    yield "z negated", dict(s, z=[-v for v in s["z"]])
    yield "z zeroed", dict(s, z=[0.0] * len(s["z"]))


def main():
  tried, accepted = {}, []
  with tempfile.TemporaryDirectory() as directory:
    path = pathlib.Path(directory) / "solution"
    for problem in nlp.suite_problems("dev"):
      subprocess.run([BUILD / "run_ipopt", problem, path, "20", *OPTIONS],
                     check=True)
      if not check(problem, path)["kkt_1e-6"]:
        continue  # The infeasible problems.
      for kind, fields in damaged_copies(read(path)):
        if kind.startswith("z ") and problem in Z_IGNORED:
          continue
        write(path, fields)
        result = check(problem, path)
        tried[kind] = tried.get(kind, 0) + 1
        if result["kkt_1e-6"]:
          accepted.append((problem, kind, result))
    sizes = nlp.load_problems()
    for problem, (objective, x) in make_references.BY_HAND.items():
      rows = sum(sizes[problem]["size"][k] for k in ("equalities",
                                                      "inequalities"))
      write(path, {"claimed_status": "failed", "x": x, "lambda": [0.0] * rows,
                   "z": [0.0] * len(x)})
      result = check(problem, path)
      if result["violation"] > 1e-9 or result["objective"] != objective:
        sys.exit(f"{problem}: the solution found by hand is wrong: {result}")
  for kind, count in tried.items():
    wrong = sum(a[1] == kind for a in accepted)
    print(f"{kind}: {count - wrong} of {count} rejected")
  for problem, kind, result in accepted:
    print(f"  accepted: {problem}, {kind}: {result}")
  return 1 if accepted else 0


if __name__ == "__main__":
  sys.exit(main())
