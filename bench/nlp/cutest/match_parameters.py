"""Finds the SIF parameters whose sizes match the published benchmark.

Development aid; its result is committed as problems.json. For every problem it
decodes each documented combination of SIF parameters and compares the number
of free-to-move variables, equalities and inequalities with the sizes Uno
printed for the AMPL model.

AMPL's presolve removes fixed variables and turns single-variable rows into
bounds, so the published row count can be lower than the SIF one. Among equal
matches the SIF default wins.
"""

import concurrent.futures
import itertools
import json
import math
import os
import re
import subprocess
import sys
import tempfile

import sif

SIF_DIR = "/opt/homebrew/opt/mastsif/share/mastsif"
PUBLISHED = os.path.expanduser(
    "~/.cache/talweg/published/nonlinear_optimization_solver_benchmark/CUTE")
MAX_COMBINATIONS = 700
# Values the published sizes imply but the SIF comments do not list.
EXTRA_VALUES = {"catena": {"N+1": ["11"]}, "vanderm4": {"N": ["9"]},
                "arglinc": {"N": ["8", "10"]}}


def published_sizes(name):
  text = open(f"{PUBLISHED}/Uno-filtersqp/{name}", errors="replace").read()
  match = re.search(
      r"(\d+) variables, (\d+) constraints \((\d+) equality, (\d+) inequality",
      text)
  return int(match[1]), int(match[3]), int(match[4])


def decode_sizes(text):
  """Returns (non-fixed variables, equalities, inequalities), or None."""
  with tempfile.TemporaryDirectory() as directory:
    open(f"{directory}/P.SIF", "w").write(text)
    try:
      out = subprocess.run(["sifdecoder", "-o", "1", "P.SIF"], cwd=directory,
                           text=True, capture_output=True, timeout=60).stdout
    except subprocess.TimeoutExpired:
      return None
  if "VARIABLES of which" not in out:
    return None
  counts = {"variable": 0, "equality": 0, "inequality": 0}
  for number, rest in re.findall(r"There (?:is|are) +(\d+) ([^\n]*)",
                                 out[:out.find("VARIABLES of which")]):
    if "variable" in rest and "fixed" not in rest:
      counts["variable"] += int(number)
    elif "inequality" in rest or "range" in rest:
      counts["inequality"] += int(number)
    elif "equality" in rest:
      counts["equality"] += int(number)
  return counts["variable"], counts["equality"], counts["inequality"]


def match_problem(name):
  path = f"{SIF_DIR}/{sif.sif_name(name)}.SIF"
  target = published_sizes(name)
  if not os.path.exists(path):
    return dict(name=name, sif=None, published=target)
  text = open(path, errors="replace").read()
  values, defaults = sif.read_parameters(text)
  if name in EXTRA_VALUES:
    values.update(EXTRA_VALUES[name])
  if math.prod(len(v) for v in values.values()) > MAX_COMBINATIONS:
    print("too many combinations", name, values)
    return dict(name=name, sif=sif.sif_name(name), published=target)
  candidates = []
  for combination in itertools.product(*values.values()):
    parameters = dict(zip(values, combination))
    sizes = decode_sizes(sif.set_parameters(text, parameters))
    if sizes is None:
      continue
    changed = sum(defaults.get(k) != v for k, v in parameters.items())
    distance = sum(abs(a - b) for a, b in zip(sizes, target))
    candidates.append((distance, changed, parameters, sizes))
  candidates.sort(key=lambda c: c[:2])
  if not candidates:
    return dict(name=name, sif=sif.sif_name(name), published=target)
  best = candidates[0]
  ties = [c[2] for c in candidates if c[0] == best[0]]
  return dict(name=name, sif=sif.sif_name(name), parameters=best[2],
              sizes=best[3], published=target, distance=best[0], ties=ties)


def main():
  names = open(f"{PUBLISHED}/small_instances.txt").read().split()
  with concurrent.futures.ThreadPoolExecutor(3) as pool:
    results = list(pool.map(match_problem, names))
  json.dump(results, open(sys.argv[1], "w"), indent=1)
  for r in results:
    if r.get("distance") != 0:
      print(r["name"], r["published"], r.get("sizes"), r.get("parameters"))
  print("Ties:")
  for r in results:
    if len(r.get("ties", [])) > 1:
      print(r["name"], r["published"], r["ties"])


if __name__ == "__main__":
  main()
