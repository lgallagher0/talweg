"""Reads the published solver logs into the common result format.

  python3 bench/nlp/published.py   # writes ~/.cache/talweg/results/published.jsonl

Source: github.com/cvanaret/nonlinear_optimization_solver_benchmark (MIT),
cloned to ~/.cache/talweg/published. These runs used AMPL models, which differ
from the SIF ones for some problems. Their claims cannot be checked, so
checked_status is null. Evaluation counts are the solvers' own.
"""

import os
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from common import results  # pylint: disable=wrong-import-position

HOME = pathlib.Path(os.path.expanduser("~/.cache/talweg"))
LOGS = HOME / "published/nonlinear_optimization_solver_benchmark/CUTE"
NUMBER = r"([-+0-9.eEdDinfa]+)"

# Per solver: the pattern of the closing status line, and patterns of counts.
# A count pattern with no match gives null. For filterSQP and Uno, "claimed"
# maps the text to our statuses; anything unlisted is "failed".
_AMPL_COUNTS = dict(objective=r"obj = (\d+)", gradient=r"grad = (\d+)",
                    constraints=r"constrs? = (\d+)", jacobian=r"Jac = (\d+)",
                    hessian=r"Hes = (\d+)")
_IPOPT_COUNTS = dict(
    objective=r"objective function evaluations\s*= (\d+)",
    gradient=r"objective gradient evaluations\s*= (\d+)",
    hessian=r"Lagrangian Hessian evaluations\s*= (\d+)")
_UNO_COUNTS = dict(objective=r"Objective evaluations:\s*(\d+)",
                   gradient=r"Objective gradient evaluations:\s*(\d+)",
                   constraints=r"Constraints evaluations:\s*(\d+)",
                   jacobian=r"Jacobian evaluations:\s*(\d+)",
                   hessian=r"Hessian evaluations:\s*(\d+)")
_IPOPT_CLAIMS = {
    "Optimal Solution Found": "converged",
    "Feasible point for square problem found": "converged",
    "Solved To Acceptable Level": "acceptable",
    "Converged to a point of local infeasibility": "infeasible",
    "Maximum Number of Iterations Exceeded": "max_iterations"
}
_UNO_CLAIMS = {
    "Feasible KKT point": "converged",
    "Infeasible stationary point": "infeasible",
    "Unbounded problem": "unbounded"
}
_IPOPT = (r"EXIT: (.*)", _IPOPT_CLAIMS, r"\nObjective\.+:\s+\S+\s+" + NUMBER,
          r"Number of Iterations\.+: (\d+)", _IPOPT_COUNTS,
          r"Total (?:CPU secs|seconds) in IPOPT[^=]*= +" + NUMBER)
_UNO = (r"Solution status:\s*(.*)", _UNO_CLAIMS,
        r"Objective value:\s*" + NUMBER, r"\nIterations:\s*(\d+)", _UNO_COUNTS,
        r"CPU time:\s*" + NUMBER)
SOLVERS = {
    "IPOPT3.12.8": _IPOPT,
    "IPOPT3.14.11": _IPOPT,
    "IPOPT3.14.20": _IPOPT,
    "Uno-filtersqp": _UNO,
    "Uno-ipopt": _UNO,
    "filterSQP": (r"filterSQP \(20020316\): (.*)", {
        "Optimal solution found": "converged",
        "Nonlinear constraints locally infeasible": "infeasible",
        "SQP termination with iter > maxiter": "max_iterations"
    }, r"objective = " + NUMBER, r"(\d+) iterations", _AMPL_COUNTS, None),
    "SNOPT": (r"SNOPT 7.5-1.2 : (.*)", {
        "Optimal solution found": "converged",
        "Nonlinear infeasibilities minimized": "infeasible",
        "Major iteration limit reached": "max_iterations"
    }, r"iterations, objective " + NUMBER, r"No. of major iterations +(\d+)",
              _AMPL_COUNTS, None),
    "MINOS": (r"MINOS 5.51: (.*)", {
        "optimal solution found": "converged",
        "infeasible problem": "infeasible",
        "unbounded": "unbounded",
        "too many major iterations": "max_iterations"
    }, r"iterations, objective " + NUMBER, r"No. of major iterations +(\d+)",
              _AMPL_COUNTS, None),
}


def last_match(pattern, text):
  found = re.findall(pattern, text) if pattern else []
  return found[-1] if found else None


def number(text):
  try:
    return float(text)
  except (TypeError, ValueError):
    return None


def parse(solver, problem):
  text = (LOGS / solver / problem).read_text(errors="replace")
  status, claims, objective, iterations, counts, time = SOLVERS[solver]
  message = (last_match(status, text) or "no status line").strip()
  claimed = next((c for start, c in claims.items()
                  if message.startswith(start)), "failed")
  record = dict(problem=problem, solver=f"published {solver}",
                version="published", config="", claimed_status=claimed,
                message=message, checked_status=None)
  record["objective"] = number(last_match(objective, text))
  record["iterations"] = number(last_match(iterations, text))
  record["evaluations"] = {
      name: number(last_match(pattern, text))
      for name, pattern in counts.items()
  }
  # IPOPT counts equalities and inequalities apart, and prints zero for a kind
  # the problem lacks. Uno 2.2.0 always prints zero Jacobians.
  for name, kind in (("constraints", "constraint"),
                     ("jacobian", "constraint Jacobian")):
    if solver.startswith("IPOPT"):
      found = re.findall(kind + r" evaluations\s*= (\d+)", text)
      record["evaluations"][name] = max(map(int, found)) if found else None
  if solver.startswith("Uno"):
    record["evaluations"]["jacobian"] = None
  record["time"] = number(last_match(time, text))
  return record


def read_all():
  names = (LOGS / "small_instances.txt").read_text().split()
  return [parse(solver, name) for solver in SOLVERS for name in names]


if __name__ == "__main__":
  RECORDS = read_all()
  results.write(HOME / "results/published.jsonl", RECORDS)
  for SOLVER in SOLVERS:
    MINE = [r for r in RECORDS if r["solver"] == f"published {SOLVER}"]
    CLAIMED = sum(r["claimed_status"] == "converged" for r in MINE)
    COUNTED = sum(r["evaluations"]["objective"] is not None for r in MINE)
    print(f"{SOLVER:<14} claims {CLAIMED} of {len(MINE)} solved; "
          f"evaluation counts for {COUNTED}")
