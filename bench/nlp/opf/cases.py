"""The cases of PGLib-OPF as benchmark problems, for nlp.py.

A problem is a case's name without `pglib_`, such as `opf_case118_ieee__api`.
problems.json has the selected ones, chosen by make_opf_list.py. The others can be
run by name; those of a held-out network are refused like the hold-out half.
"""

import json
import os
import pathlib
import re

HERE = pathlib.Path(__file__).parent
DATA = pathlib.Path(
    os.environ.get("TALWEG_PGLIB",
                   os.path.expanduser("~/.cache/talweg/pglib-opf")))
# Part of the cache key of results. Change it when the model changes.
MODEL_VERSION = 1


def split_name(problem):
  """('case118_ieee', 'api') for 'opf_case118_ieee__api'; 'base' without one."""
  network, _, condition = problem.removeprefix("opf_").partition("__")
  return network, condition or "base"


def path(problem):
  _, condition = split_name(problem)
  folder = DATA if condition == "base" else DATA / condition
  return folder / f"pglib_{problem}.m"


def stamp(problem):
  """Text that changes with the problem, or None without the case file."""
  commit = DATA / ".commit"
  if not path(problem).exists() or not commit.exists():
    return None
  return f"{commit.read_text().strip()} model {MODEL_VERSION}"


def read_baseline():
  """{problem: {buses, branches, objective}} from the tables in BASELINE.md. The
  objective is IPOPT's, to five digits, or None if it found no solution."""
  cases = {}
  for line in (DATA / "BASELINE.md").read_text().splitlines():
    if not line.startswith("| pglib_opf"):
      continue
    cells = [c.strip() for c in line.strip("| ").split("|")]
    number = re.fullmatch(r"-?\d\.\d+e[+-]\d+", cells[4])
    cases[cells[0].removeprefix("pglib_")] = dict(
        buses=int(cells[1]), branches=int(cells[2]),
        objective=float(cells[4]) if number else None)
  return cases


def load_problems():
  """The selected problems, then every other case that is on this machine."""
  selected = json.loads((HERE / "problems.json").read_text())
  halves = json.loads((HERE / "networks.json").read_text())
  names = {p["name"] for p in selected}
  others = []
  if (DATA / "BASELINE.md").exists():
    for name in read_baseline():
      if name not in names:
        half = halves.get(split_name(name)[0], "opf-small")
        others.append(dict(name=name, half=f"{half}-other"))
  return selected + others


def references():
  """Published objectives, in the form of references.json."""
  if not (DATA / "BASELINE.md").exists():
    return {}
  return {name: dict(objective=c["objective"])
          for name, c in read_baseline().items() if c["objective"] is not None}
