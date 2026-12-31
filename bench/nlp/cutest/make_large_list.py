"""Selects the large sparse problems. Writes problems_large.json.

  python3 make_large_list.py survey.json --survey   (30 minutes, 4 processes)
  python3 make_large_list.py survey.json

The rule, written down before any solver ran on these problems:

1. Candidates are all SIF files of MASTSIF with analytic second derivatives
   that are not linear programs (classification `L.L`, `L.B`, `L.N`), and have
   no more equations than free variables. More equations than variables are
   data-fitting residuals, which have no solution as constraints.
2. A file with parameters is decoded for its documented parameter values, and
   the sizes come from the decoder. Each file gets a target size of 300, 1500 or
   6000 variables from a hash of its name, and the documented size closest to
   the target, by ratio, is used. It must have 100 to 15000 variables that are
   not fixed, and at most 15000 rows.
3. Problems are sorted into the types below, by the class of the objective and
   by the rows that the decoder counts.
4. A family is the first four letters of the name. Each family gives at most one
   problem per type and two in total.
5. Each type takes its first PER_TYPE problems in the order of a hash of the
   name. Types with few candidates are filled first.
6. Whole families go to the tuning or hold-out half, by a hash of the family.
7. A problem is dropped only for the reasons in DROPPED, which hold for every
   solver: it does not compile, it has more than two million nonzeros in the
   Jacobian and the lower triangle of the Hessian, its functions are undefined
   at the start, or evaluating each of them once takes over a second. The next
   one in the order replaces it. `check_solution <name> --describe` prints
   these numbers.

No rule looks at whether any solver succeeds. The limit on evaluation time was
added after the first list was compiled, also before any solver ran.
"""

import argparse
import concurrent.futures
import hashlib
import itertools
import json
import math
import pathlib
import re
import subprocess
import tempfile

import build_problems
import sif

HERE = pathlib.Path(__file__).parent
PER_TYPE = 14
MAX_PER_FAMILY = 2
MIN_VARIABLES, MAX_VARIABLES, MAX_ROWS = 100, 15000, 15000
TARGETS = (300, 1500, 6000)
MAX_COMBINATIONS = 24
# By name: why no solver can be given this problem.
DROPPED = {
    "CHARDIS12": "2.0 million nonzeros",
    "MSQRTALS": "12 million nonzeros",
    "NET3": "undefined at the start",
    "PATTERNLS": "8 s per evaluation",
    "ROSEPETAL": "2.0 million nonzeros",
    "SCW2": "2.0 million nonzeros",
    "TRIGON1": "8 s per evaluation",
}


def digest(text):
  return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def combinations(text):
  """Documented parameter values: every combination, or else the k-th value of
  all parameters and changes of one parameter at a time."""
  values, defaults = sif.read_parameters(text)

  def is_sane(value):
    return not value.isdigit() or int(value) <= 2 * MAX_VARIABLES

  values = {k: [v for v in vs if is_sane(v)] or vs[:1]
            for k, vs in values.items()}
  if math.prod(len(v) for v in values.values()) <= MAX_COMBINATIONS:
    return [dict(zip(values, c)) for c in itertools.product(*values.values())]
  start = {k: defaults.get(k, vs[0]) for k, vs in values.items()}
  start = {k: v if v in values[k] else values[k][-1] for k, v in start.items()}
  found = [start]
  for k in range(max(len(v) for v in values.values())):
    found.append({n: vs[min(k, len(vs) - 1)] for n, vs in values.items()})
  for name, vs in values.items():
    found += [{**start, name: v} for v in vs]
  unique = {json.dumps(c, sort_keys=True): c for c in found}
  return list(unique.values())[:2 * MAX_COMBINATIONS]


def decode(text):
  """Counts of variables and rows by kind, or None."""
  with tempfile.TemporaryDirectory() as directory:
    pathlib.Path(directory, "P.SIF").write_text(text)
    try:
      out = subprocess.run(["sifdecoder", "-o", "1", "P.SIF"], cwd=directory,
                           text=True, capture_output=True, errors="replace",
                           timeout=30).stdout
    except subprocess.TimeoutExpired:
      return None
  if "VARIABLES of which" not in out:
    return None
  c = dict(n=0, equalities=0, inequalities=0, nonlinear=0, bounded=0)
  for number, rest in re.findall(r"There (?:is|are) +(\d+) ([^\n]*)",
                                 out[:out.find("VARIABLES of which")]):
    number = int(number)
    if "variable" in rest:
      if "fixed" not in rest:
        c["n"] += number
        if "free" not in rest:
          c["bounded"] += number
      continue
    if "constraint" not in rest:
      continue
    c["equalities" if "equality" in rest and "inequality" not in rest else
      "inequalities"] += number
    if "nonlinear" in rest:
      c["nonlinear"] += number
  return c


def classify(text):
  match = re.search(r"classification\s+(?:C-C)?([A-Z]{2})([RI])(\d)", text, re.I)
  return (match[1].upper(), match[3]) if match else (None, None)


def survey(path):
  text = path.read_text(errors="replace")
  kind, order = classify(text)
  if kind is None or order != "2" or re.match("L[LBN]", kind):
    return None
  sizes = []
  for parameters in combinations(text):
    counts = decode(sif.set_parameters(text, parameters))
    if counts is not None:
      sizes.append(dict(parameters=parameters, **counts))
  return dict(sif=path.stem, kind=kind, sizes=sizes)


def choose_size(entry):
  """The documented size closest to this file's target, or None."""
  target = TARGETS[digest("size " + entry["sif"]) % len(TARGETS)]
  fitting = [s for s in entry["sizes"]
             if MIN_VARIABLES <= s["n"] <= MAX_VARIABLES
             and s["equalities"] + s["inequalities"] <= MAX_ROWS
             and s["equalities"] <= s["n"]]
  return min(fitting, default=None,
             key=lambda s: (abs(math.log(s["n"] / target)), str(s)))


def problem_type(kind, s):
  rows = s["equalities"] + s["inequalities"]
  if rows == 0:
    if s["bounded"] > 0:
      return "bounds"
    return "least squares" if kind[0] == "S" else "unconstrained"
  if s["nonlinear"] == 0:
    return "quadratic program" if kind[0] == "Q" else "linear constraints"
  if s["inequalities"] == 0:
    few = s["n"] - s["equalities"] <= 0.1 * s["n"]
    return "equalities, few freedoms" if few else "equalities"
  return "inequalities" if s["equalities"] == 0 else "mixed"


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("survey", type=pathlib.Path)
  parser.add_argument("--survey", dest="run", action="store_true")
  args = parser.parse_args()
  if args.run:
    files = sorted(build_problems.MASTSIF.glob("*.SIF"))
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
      entries = [e for e in pool.map(survey, files) if e is not None]
    args.survey.write_text(json.dumps(entries))

  types = {}
  for entry in json.loads(args.survey.read_text()):
    size = choose_size(entry)
    if size is not None and entry["sif"] not in DROPPED:
      types.setdefault(problem_type(entry["kind"], size), []).append(
          (entry, size))
  chosen, per_family = [], {}
  for name, candidates in sorted(types.items(), key=lambda t: len(t[1])):
    candidates.sort(key=lambda c: digest(c[0]["sif"]))
    families = set()
    for entry, size in candidates:
      family = entry["sif"][:4]
      if len(families) == PER_TYPE:
        break
      if family in families or per_family.get(family, 0) == MAX_PER_FAMILY:
        continue
      families.add(family)
      per_family[family] = per_family.get(family, 0) + 1
      chosen.append(dict(
          name="large_" + entry["sif"].lower(), sif=entry["sif"],
          parameters=size["parameters"], family=family, type=name,
          half="large-" + (
              "tune" if digest("half " + family) % 2 == 0 else "holdout"),
          size={k: size[k] for k in ("n", "equalities", "inequalities")}))
    print(f"{name:<26} {len(candidates):4} candidates, {len(families)} chosen")
  # The quick suite: of each type, the smallest two for tuning.
  for name in types:
    members = [p for p in chosen
               if p["type"] == name and p["half"] == "large-tune"]
    members.sort(key=lambda p: (sum(p["size"].values()), p["name"]))
    for p in members[:2]:
      p["dev"] = True
  chosen.sort(key=lambda p: p["name"])
  lines = ",\n".join(json.dumps(p) for p in chosen)
  (HERE / "problems_large.json").write_text(f"[\n{lines}\n]\n")
  print(len(chosen), "problems,",
        sum(p["half"] == "large-tune" for p in chosen), "in the tuning half")


if __name__ == "__main__":
  main()
