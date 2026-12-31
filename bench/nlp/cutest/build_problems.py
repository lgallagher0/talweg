"""Decodes and compiles the problems in problems.json and problems_large.json,
once per machine.

Each problem becomes ~/.cache/talweg/cutest/problems/<name>/ with OUTSDIF.d
(data) and problem.dylib or .so (code). Up-to-date problems are skipped, and each one
is built in a temporary directory and then moved, so concurrent runs are safe.

A machine without SIFDecode and the 378 MB of SIF files can take the decoded
problems from one that has them:

  build_problems.py --decode DIR    here: writes DIR/<name>/, compiles nothing
  build_problems.py --decoded DIR   there: compiles what is in DIR
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import sif

HERE = pathlib.Path(__file__).parent
ROOT = pathlib.Path(
    os.environ.get("TALWEG_CUTEST",
                   os.path.expanduser("~/.cache/talweg/cutest"))) / "problems"
MASTSIF = pathlib.Path(
    os.environ.get("MASTSIF", "/opt/homebrew/opt/mastsif/share/mastsif"))
COMPILE = ["gfortran", "-O2", "-fPIC", "-w"]
if sys.platform == "darwin":
  COMPILE += ["-dynamiclib", "-undefined", "dynamic_lookup", "-o",
              "problem.dylib"]
else:
  COMPILE += ["-shared", "-o", "problem.so"]


def load_problems():
  problems = []
  for name in ("problems.json", "problems_large.json"):
    problems += json.loads((HERE / name).read_text())
  return problems


def read_sif(problem):
  directory = HERE / "sif_files" if problem.get("local") else MASTSIF
  return (directory / f"{problem['sif']}.SIF").read_text(errors="replace")


def decode(problem, folder):
  """Writes OUTSDIF.d and the Fortran sources. Returns an error or None."""
  folder.mkdir(parents=True, exist_ok=True)
  text = sif.set_parameters(read_sif(problem), problem["parameters"])
  (folder / "P.SIF").write_text(text)
  done = subprocess.run(["sifdecoder", "P.SIF"], cwd=folder, text=True,
                        errors="replace", capture_output=True)
  if not (folder / "OUTSDIF.d").exists():
    return f"sifdecoder failed: {done.stdout[-500:]}"
  return None


def build(problem, decoded=None):
  """Returns an error message, or None on success.

  Takes the decoded problem from the folder `decoded`, if given.
  """
  if decoded is None:
    text = sif.set_parameters(read_sif(problem), problem["parameters"])
  elif (decoded / problem["name"] / "P.SIF").exists():
    text = (decoded / problem["name"] / "P.SIF").read_text(
        errors="replace")
  else:
    return f"not in {decoded}"
  stamp = hashlib.sha256((text + " ".join(COMPILE)).encode()).hexdigest()
  target = ROOT / problem["name"]
  stamp_file = target / "stamp"
  if stamp_file.exists() and stamp_file.read_text() == stamp:
    return None
  work = pathlib.Path(tempfile.mkdtemp(dir=ROOT, prefix=".build-"))
  try:
    if decoded is not None:
      shutil.copytree(decoded / problem["name"], work, dirs_exist_ok=True)
    elif error := decode(problem, work):
      return error
    sources = sorted(p.name for p in work.glob("*.f"))
    result = subprocess.run(COMPILE + sources, cwd=work, text=True,
                            errors="replace", capture_output=True)
    if result.returncode != 0:
      return f"gfortran failed: {result.stderr[-500:]}"
    for source in work.glob("*.f"):
      source.unlink()
    (work / "stamp").write_text(stamp)
    if target.exists():
      shutil.rmtree(target)
    os.rename(work, target)
    return None
  finally:
    shutil.rmtree(work, ignore_errors=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--jobs", type=int, default=3)
  parser.add_argument("--decode", type=pathlib.Path, metavar="DIR")
  parser.add_argument("--decoded", type=pathlib.Path, metavar="DIR")
  args = parser.parse_args()
  problems = load_problems()
  ROOT.mkdir(parents=True, exist_ok=True)
  if args.decode is not None:
    work = lambda p: decode(p, args.decode / p["name"])
  else:
    work = lambda p: build(p, args.decoded)
  with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
    errors = list(pool.map(work, problems))
  failures = [(p["name"], e) for p, e in zip(problems, errors) if e]
  for name, error in failures:
    print(f"{name}: {error}", file=sys.stderr)
  print(f"{len(problems) - len(failures)} of {len(problems)} problems ready "
        f"in {args.decode or ROOT}")
  return 1 if failures else 0


if __name__ == "__main__":
  sys.exit(main())
