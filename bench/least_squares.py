#!/usr/bin/env python3
"""Fits the NIST nonlinear regression problems and judges the answers.

  tw bench least_squares
  tw bench least_squares --option preset=ProximalAl --verbose

All 27 problems, each from both of NIST's starting points. The solver's claims
are not used: the models below are independent of the C++ ones, and a fit counts
if the sum of squares it reaches is the certified one and its parameters agree
with the certified ones to --digits digits. NIST calls 4 digits a success.
"""

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys

BENCH = pathlib.Path(__file__).resolve().parent
DATA = BENCH / "least_squares/nist.txt"

exp = math.exp


def rational(above):
  def model(b, x):
    top = sum(c * x**i for i, c in enumerate(b[:above]))
    return top / (1 + sum(c * x**(i + 1) for i, c in enumerate(b[above:])))
  return model


def growth(b, x):
  return b[0] * (1 - exp(-b[1] * x))


def chwirut(b, x):
  return exp(-b[0] * x) / (b[1] + b[2] * x)


def lanczos(b, x):
  return sum(b[i] * exp(-b[i + 1] * x) for i in (0, 2, 4))


def gauss(b, x):
  return (b[0] * exp(-b[1] * x) + b[2] * exp(-((x - b[3]) / b[4])**2)
          + b[5] * exp(-((x - b[6]) / b[7])**2))


def enso(b, x):
  def wave(period, c, s):
    turn = 2 * math.pi * x / period
    return c * math.cos(turn) + s * math.sin(turn)
  return b[0] + wave(12, *b[1:3]) + wave(*b[3:6]) + wave(*b[6:9])


MODELS = {
    "Misra1a": growth,
    "Misra1b": lambda b, x: b[0] * (1 - (1 + b[1] * x / 2)**-2),
    "Misra1c": lambda b, x: b[0] * (1 - (1 + 2 * b[1] * x)**-0.5),
    "Misra1d": lambda b, x: b[0] * b[1] * x / (1 + b[1] * x),
    "BoxBOD": growth,
    "Chwirut1": chwirut,
    "Chwirut2": chwirut,
    "Lanczos1": lanczos,
    "Lanczos2": lanczos,
    "Lanczos3": lanczos,
    "Gauss1": gauss,
    "Gauss2": gauss,
    "Gauss3": gauss,
    "DanWood": lambda b, x: b[0] * x**b[1],
    "Kirby2": rational(3),
    "Hahn1": rational(4),
    "Thurber": rational(4),
    "Nelson": lambda b, x, z: b[0] - b[1] * x * exp(-b[2] * z),
    "MGH17": lambda b, x: b[0] + b[1] * exp(-b[3] * x) + b[2] * exp(-b[4] * x),
    "Roszman1": lambda b, x: (
        b[0] - b[1] * x - math.atan(b[2] / (x - b[3])) / math.pi),
    "ENSO": enso,
    "MGH09": lambda b, x: b[0] * (x * x + x * b[1]) / (x * x + x * b[2] + b[3]),
    "MGH10": lambda b, x: b[0] * exp(b[1] / (x + b[2])),
    "Rat42": lambda b, x: b[0] / (1 + exp(b[1] - b[2] * x)),
    "Rat43": lambda b, x: b[0] / (1 + exp(b[1] - b[2] * x))**(1 / b[3]),
    "Eckerle4": lambda b, x: b[0] / b[1] * exp(-0.5 * ((x - b[2]) / b[1])**2),
    "Bennett5": lambda b, x: b[0] * (b[1] + x)**(-1 / b[2]),
}


def load_problems():
  text = "\n".join(line for line in DATA.read_text().splitlines()
                   if not line.startswith("#"))
  problems = {}
  for block in text.strip().split("\n\n"):
    head, *lines = block.strip().splitlines()
    problems[head.split()[1]] = {
        "certified": [float(v) for v in lines[2].split()[1:]],
        "sum": float(lines[3].split()[1]),
        "data": [[float(v) for v in line.split()] for line in lines[4:]],
    }
  return problems


def sum_of_squares(name, data, b):
  total = 0.0
  for y, *x in data:
    try:
      fitted = MODELS[name](b, *x)
      total += (fitted - (math.log(y) if name == "Nelson" else y))**2
    except (OverflowError, ZeroDivisionError, TypeError, ValueError):
      return math.inf
  return total


def judge(problem, record, digits):
  """Adds the number of correct digits, the sum of squares and the verdict."""
  b = record["solution"]
  error = max(abs(v / c - 1) for v, c in zip(b, problem["certified"]))
  record["digits"] = min(11.0, -math.log10(max(error, 1e-11))
                         if math.isfinite(error) else 0.0)
  record["sum"] = sum_of_squares(record["problem"], problem["data"], b)
  # Lanczos1 fits its data to roundoff.
  same_sum = record["sum"] <= problem["sum"] * (1 + 1e-6) + 1e-20
  record["solved"] = same_sum and record["digits"] >= digits
  return record


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--option", action="append", default=[])
  parser.add_argument("--digits", type=float, default=4.0)
  parser.add_argument("--repeats", type=int, default=1,
                      help="solves per fit; the fastest is reported")
  parser.add_argument("--verbose", action="store_true")
  args = parser.parse_args()
  build = pathlib.Path(os.environ.get("TALWEG_BUILD_DIR",
                                      BENCH.parent / "build/release"))
  options = args.option
  if not any(option.startswith("preset=") for option in options):
    options = ["preset=LevenbergMarquardt", *options]
  output = subprocess.run(
      [build / "bench/bench_least_squares", DATA, str(args.repeats), *options],
      check=True, capture_output=True, text=True).stdout

  problems = load_problems()
  records = [judge(problems[r["problem"]], r, args.digits)
             for r in map(json.loads, output.replace("nan", "NaN")
                          .replace("inf", "Infinity").splitlines())]
  if len(records) != 2 * len(problems):
    sys.exit(f"expected {2 * len(problems)} fits, got {len(records)}")
  for start in (1, 2):
    part = [r for r in records if r["start"] == start]
    solved = [r for r in part if r["solved"]]
    print(f"start {start}: {len(solved)} of {len(part)} certified to "
          f"{args.digits:g} digits, {sum(r['digits'] >= 6 for r in solved)} to "
          f"6, {sum(r['iterations'] for r in part)} iterations, "
          f"{1e3 * sum(r['seconds'] for r in part):.2f} ms")
  for r in records:
    if args.verbose or not r["solved"]:
      print(f"  {r['problem']:9} start {r['start']}  {r['claimed']:15} "
            f"{r['iterations']:4} it {r['rejected']:4} rejected  "
            f"{r['digits']:4.1f} digits  sum {r['sum']:.6e} "
            f"(certified {problems[r['problem']]['sum']:.6e})")


if __name__ == "__main__":
  main()
