#!/usr/bin/env python3
"""Shows that the control problem checker is right and rejects wrong answers.

  tw build -p release bench_ocp && bench/ocp/test_checker.py

Solves a few problems with every solver. For each answer it

1. derives the residuals again from the CasADi definitions, without the exported
   C code, and compares them with the checker's;
2. damages one state, control, parameter or multiplier at a time, by stage and
   kind, and expects the checker to reject every copy.
"""

import json
import os
import pathlib
import subprocess
import sys
import tempfile

BENCH = pathlib.Path(__file__).resolve().parents[1]
VENV = pathlib.Path.home() / ".cache/talweg/venv/bin/python"
if sys.prefix == sys.base_prefix and VENV.exists():
  os.execv(VENV, [str(VENV), __file__, *sys.argv[1:]])
sys.path[:0] = [str(BENCH), str(BENCH / "ocp")]
# pylint: disable=wrong-import-position
import casadi as ca
import numpy as np
import export
import model
import nlp
import ocp
import registry

# Parameters, free initial states, path constraints of both kinds, bounds,
# lifted states, costs of both kinds.
PROBLEMS = ["brachistochrone", "double_oscillator", "car_obstacles", "jackson",
            "pendulum-lifted_midpoint", "insurance", "rocket"]
BUILD = nlp.DEFAULT_BUILD / "bench"
OPTIONS = {
    "ipopt": ocp.CONFIGS["ipopt", "strict8"],
    "fatrop": ocp.CONFIGS["fatrop", "strict8"],
    "talweg": [],
}
SKIP = [("ipopt", "insurance")]  # Takes most of a minute.


def read(path):
  fields = dict(line.partition(" ")[::2]
                for line in path.read_text().splitlines())
  for key in ("x", "lambda", "z"):
    fields[key] = np.array([float(v) for v in fields[key].split()[1:]])
  return fields


def write(path, fields):
  path.write_text("".join(
      f"{key} {value}\n" if isinstance(value, str) else
      f"{key} {len(value)} {' '.join(repr(float(v)) for v in value)}\n"
      for key, value in fields.items()))


def check(problem, path):
  return json.loads(subprocess.run(
      [BUILD / "check_ocp_solution", problem, path], capture_output=True,
      text=True, check=True).stdout)


class Derived:
  """The first-order conditions of one problem, stage by stage."""

  def __init__(self, entry):
    self.tr = model.transcribe(entry.problem, entry.scheme)
    self.data = {k: np.array(v, float)
                 for k, v in model.bounds_and_guess(self.tr).items()}
    self.n, self.nx = entry.problem.horizon, entry.problem.nx
    self.nu, self.np = self.tr.run.nu, entry.problem.np
    self.stages = [self._stage(self.tr.run), self._stage(self.tr.term)]

  def _stage(self, kind):
    """Values of a stage, and the gradient of its part of
    cost + y' (f - x_next) + w' c with respect to its own variables."""
    sym = type(kind.v)
    dynamics = kind.dynamics if kind.dynamics is not None else sym.zeros(0, 1)
    y = sym.sym("y", dynamics.numel())
    w = sym.sym("w", kind.constraints.numel())
    cost = ca.sumsqr(kind.residuals) / 2
    if kind.cost is not None:
      cost += kind.cost
    part = cost + ca.dot(y, dynamics) + ca.dot(w, kind.constraints)
    return ca.Function("stage", [kind.k, kind.v, y, w], [
        cost, dynamics, kind.constraints, ca.gradient(part, kind.v)])

  def residuals(self, s):
    n, nx, nu, d = self.n, self.nx, self.nu, self.data
    x, lam, z = s["x"], s["lambda"], s["z"]
    p = x[n * (nx + nu) + nx:]
    nc = self.tr.run.constraints.numel()
    slope, objective = np.array(z), 0.0
    violation, complementarity, wrong_sign = 0.0, 0.0, 0.0
    sizes = []

    def bounded(value, multiplier, low, high, row):
      """One quantity with bounds; `row` if it is not a variable."""
      nonlocal violation, complementarity, wrong_sign
      violation = max(violation, low - value, value - high)
      if row or (low < high and np.isfinite([low, high]).any()):
        sizes.append(abs(multiplier))
      if low == high or multiplier == 0:
        return
      # L = f + m g: at an upper bound m >= 0, at a lower bound m <= 0.
      distance = high - value if multiplier > 0 else value - low
      if np.isinf(distance):
        wrong_sign = max(wrong_sign, abs(multiplier))
      else:
        complementarity = max(complementarity, abs(multiplier * distance))

    fixed = np.zeros(len(x), bool)
    for k in range(n + 1):
      at, row = k * (nx + nu), k * (nx + nc)
      own = nx + (nu if k < n else 0)
      y = lam[row:row + nx] if k < n else []
      w = lam[row + nx:row + nx + nc] if k < n else lam[row:]
      cost, following, c, gradient = (
          np.asarray(a).ravel() for a in self.stages[k == n](
              k, np.concatenate([x[at:at + own], p]), y, w))
      objective += cost[0]
      slope[at:at + own] += gradient[:own]
      slope[len(x) - self.np:] += gradient[own:]
      if k < n:
        gap = following - x[at + nx + nu:at + 2 * nx + nu]
        slope[at + nx + nu:at + 2 * nx + nu] -= y
        for g, m in zip(gap, y):
          bounded(g, m, 0.0, 0.0, True)
      first = k * nc
      for i, (value, m) in enumerate(zip(c, w)):
        bounded(value, m, d["c_lower"][first + i], d["c_upper"][first + i],
                True)
      for i in range(own):
        if k == 0 and i < nx and not d["initial_free"][i]:
          low = high = d["initial_state"][i]
        elif i < nx:
          low, high = d["x_lower"][k * nx + i], d["x_upper"][k * nx + i]
        else:
          low, high = (d[f"u_{e}"][k * nu + i - nx] for e in ("lower", "upper"))
        fixed[at + i] = low == high
        bounded(x[at + i], z[at + i], low, high, False)
    for i in range(self.np):
      bounded(p[i], z[len(x) - self.np + i], d["p_lower"][i], d["p_upper"][i],
              False)
    return dict(
        objective=objective, violation=violation,
        stationarity=max(np.abs(slope[~fixed]).max(), wrong_sign),
        complementarity=complementarity,
        multiplier_scale=max(100.0, np.mean(sizes)) / 100), slope, fixed

  def damages(self, s, fixed):
    """Yields (what, copy) with one number changed."""
    n, nx, nu = self.n, self.nx, self.nu
    nc = self.tr.run.constraints.numel()
    middle = n // 2
    at, row = middle * (nx + nu), middle * (nx + nc)
    places = [("first state", "x", 0), ("state", "x", at),
              ("control", "x", at + nx), ("last state", "x", n * (nx + nu)),
              ("first dynamics multiplier", "lambda", 0),
              ("dynamics multiplier", "lambda", row),
              ("last dynamics multiplier", "lambda", (n - 1) * (nx + nc)),
              ("state bound multiplier", "z", at),
              ("control bound multiplier", "z", at + nx),
              ("last state bound multiplier", "z", n * (nx + nu))]
    if nc:
      places.append(("constraint multiplier", "lambda", row + nx))
    if self.tr.term.constraints.numel():
      places.append(("terminal multiplier", "lambda", len(s["lambda"]) - 1))
    if self.np:
      places += [("parameter", "x", len(s["x"]) - 1),
                 ("parameter bound multiplier", "z", len(s["x"]) - 1)]
    for what, key, i in places:
      if key == "z" and fixed[i]:
        continue
      for change in (1e-2, -1e-2):
        copy = dict(s, **{key: s[key].copy()})
        copy[key][i] += change
        yield f"{what} {change:+}", copy
    for key in ("lambda", "z"):
      if np.abs(s[key][~fixed] if key == "z" else s[key]).max() > 1e-3:
        yield f"{key} negated", dict(s, **{key: -s[key]})
    copy = dict(s, x=s["x"].copy())
    copy["x"][at] = np.nan
    yield "NaN state", copy
    # The multipliers of each gap moved to the next stage: an off-by-one.
    yield "shifted multipliers", dict(s, **{"lambda": np.roll(s["lambda"], nx)})


def main():
  bad, accepted, compared, damaged = 0, 0, 0, 0
  entries = [registry.entries()[name] for name in PROBLEMS]
  ocp.export_problems(entries, 4)
  nlp.PROBLEM_ROOT = export.OUT
  with tempfile.TemporaryDirectory() as folder:
    path = pathlib.Path(folder) / "solution"
    for entry in entries:
      derived = Derived(entry)
      for solver, options in OPTIONS.items():
        if (solver, entry.id) in SKIP:
          continue
        subprocess.run([BUILD / f"run_ocp_{solver}", entry.id, path, "60",
                        *options], check=True, timeout=90)
        solution = read(path)
        checked = check(entry.id, path)
        name = f"{entry.id} by {solver}"
        if not checked["kkt_1e-6"]:
          bad += 1
          print(f"{name}: no verified solution to start from")
          continue
        ours, slope, fixed = derived.residuals(solution)
        compared += 1
        # Rounding differs: sums of large terms leave about 1e-12 of them.
        slack = 1e-11 * max(1.0, np.abs(solution["lambda"]).max(),
                            np.abs(solution["x"]).max())
        for key, value in ours.items():
          if abs(value - checked[key]) > slack:
            bad += 1
            print(f"{name}: {key} is {value}, the checker says {checked[key]}")
        # The checker cannot see z of a fixed entry, but it should be right.
        if fixed.any() and np.abs(slope[fixed]).max() > 1e-4:
          bad += 1
          print(f"{name}: wrong multipliers of the initial state, by "
                f"{np.abs(slope[fixed]).max():.1e}")
        for what, copy in derived.damages(solution, fixed):
          write(path, copy)
          damaged += 1
          if check(entry.id, path)["kkt_1e-6"]:
            accepted += 1
            print(f"{name}: accepted with {what}")
  print(f"{compared} answers compared, {bad} problems; {accepted} of {damaged} "
        "damaged answers accepted")
  return bad + accepted > 0


if __name__ == "__main__":
  sys.exit(main())
