"""Turns the output of match_parameters.py into problems.json.

  python3 match_parameters.py match.json
  python3 make_problem_list.py match.json
"""

import hashlib
import json
import pathlib
import sys

import build_problems
import match_parameters
import sif

# Problems whose SIF file or parameters the size match cannot settle.
OVERRIDES = {
    # The published objective 454/74 implies 20 rows. AMPL drops two variables
    # that do not appear, leaving 8.
    "arglinb": dict(parameters={"N": "10", "M": "20"}),
    "arglinc": dict(parameters={"N": "10", "M": "20"}),
    # The published models are least-squares versions.
    "methanb8": dict(sif="METHANB8LS", parameters={}),
    "methanl8": dict(sif="METHANL8LS", parameters={}),
    # Not in MASTSIF, so written here.
    "nasty": dict(sif="NASTY", parameters={}, local=True),
    "nuffield_continuum": dict(sif="NUFFCONT", parameters={}, local=True),
}

# The second derivatives in these SIF files disagree with finite differences of
# the first ones, at every step size; for himmelbb, himmelbf and hs070 the
# mistake is visible in the file. Values and first derivatives are right.
WRONG_HESSIAN = {
    "avion2", "gulf", "himmelbb", "himmelbf", "hs070", "hs085", "maxlika",
    "watson"
}
# Small infeasible problems for the development set. Not part of the 429.
EXTRA = [
    dict(name="infball", sif="INFBALL", parameters={}, local=True),
    dict(name="infline", sif="INFLINE", parameters={}, local=True),
]


def add_size(problem):
  text = sif.set_parameters(build_problems.read_sif(problem),
                            problem["parameters"])
  problem["size"] = dict(zip(("n", "equalities", "inequalities"),
                             match_parameters.decode_sizes(text)))


def half(name):
  """The plan's hold-out rule: a hash of the name picks the half."""
  digest = hashlib.sha256(name.encode()).digest()
  return "tune" if digest[0] % 2 == 0 else "holdout"


def main():
  problems = []
  for entry in json.load(open(sys.argv[1])):
    problem = dict(name=entry["name"], sif=entry["sif"],
                   parameters=entry.get("parameters", {}))
    problem.update(OVERRIDES.get(entry["name"], {}))
    problem["half"] = half(entry["name"])
    if entry["name"] in WRONG_HESSIAN:
      problem["wrong_hessian"] = True
    # Without fixed variables. AMPL also drops rows with one variable, and some
    # AMPL models differ from the SIF ones, so the two sizes can disagree.
    add_size(problem)
    n, equalities, inequalities = entry["published"]
    problem["published_size"] = dict(n=n, equalities=equalities,
                                     inequalities=inequalities)
    problems.append(problem)
  for problem in EXTRA:
    problem["half"] = "extra"
    add_size(problem)
    problems.append(problem)
  same = sum(p["size"] == p.get("published_size") for p in problems)
  path = pathlib.Path(__file__).parent / "problems.json"
  lines = ",\n".join(json.dumps(p) for p in problems)
  path.write_text(f"[\n{lines}\n]\n")
  print(len(problems), "problems,",
        sum(p["half"] == "tune" for p in problems), "in the tuning half,",
        same, "with the published size")


if __name__ == "__main__":
  main()
