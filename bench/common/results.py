"""The result format shared by every solver, as JSON lines.

Fields of one record:
  problem, solver, version
  config            Options as text, "" for the solver's defaults.
  claimed_status    What the solver says: converged, acceptable, infeasible,
                    unbounded, max_iterations, time_limit, failed or crashed.
  message           The solver's own words.
  checked_status    What the independent checker finds. See `judge`.
                    Null for published results, which cannot be checked.
  solved_1e-8       The point also passes at 1e-8.
  objective         Recomputed at the returned point.
  gap               (objective - best known) / max(1, |best known|), or null.
  violation, stationarity, complementarity, multiplier_scale,
  infeasibility_stationarity
                    From the checker. Null means not finite.
  iterations
  evaluations       {objective, gradient, constraints, jacobian, hessian}
  time              Seconds in the solver, without opening the problem.
  evaluation_time   Part of it spent in the problem's functions, or null.
  details           Numbers that only some solvers report: for talweg, seconds in
                    setup, evaluation, linear algebra (with QPs) and the rest,
                    and factorizations. Solver::Create is in `time` only.
  memory_mb         Peak memory of the solver's process, with the problem. Missing
                    if it was killed.
  timed_alone       True under `tw time`. Compare times only then.
"""

import json

# A violation is stationary if a unit step changes it by less than this,
# relative to its size.
INFEASIBLE_STATIONARITY = 1e-4
# Nearly feasible points say little about infeasibility: at a degenerate
# solution the Jacobian vanishes together with the violation.
INFEASIBLE_VIOLATION = 1e-5
UNBOUNDED_OBJECTIVE = -1e10


def judge(claimed, check):
  """Turns the checker's numbers into one word.

  solved      A KKT point at 1e-6, whatever the solver claimed.
  infeasible  The solver claims infeasibility, and the point is a stationary
              point of the constraint violation. Local, not a proof.
  unbounded   The solver claims it, at a feasible point below -1e10.
  feasible    Feasible at 1e-6, but not a KKT point.
  failed      None of these.
  """
  if check["kkt_1e-6"]:
    return "solved"
  violation = check["violation"]
  if violation is None:
    return "failed"
  stationarity = check["infeasibility_stationarity"]
  if (claimed == "infeasible" and stationarity is not None and
      stationarity <= INFEASIBLE_STATIONARITY and
      violation >= INFEASIBLE_VIOLATION):
    return "infeasible"
  if violation <= 1e-6:
    if claimed == "unbounded" and check["objective"] < UNBOUNDED_OBJECTIVE:
      return "unbounded"
    return "feasible"
  return "failed"


def is_success(record, infeasible_problems=()):
  """True for a verified solution, or a verified claim on a problem known to
  be infeasible. Published results have only their claim to go by."""
  if record["checked_status"] is None:
    return (record["claimed_status"] == "converged" or
            (record["claimed_status"] == "infeasible" and
             record["problem"] in infeasible_problems))
  return (record["checked_status"] == "solved" or
          (record["checked_status"] == "infeasible" and
           record["problem"] in infeasible_problems))


def gap(objective, best):
  if objective is None or best is None:
    return None
  return (objective - best) / max(1.0, abs(best))


def read(path):
  with open(path) as file:
    return [json.loads(line) for line in file if line.strip()]


def write(path, records):
  with open(path, "w") as file:
    for record in records:
      file.write(json.dumps(record) + "\n")
