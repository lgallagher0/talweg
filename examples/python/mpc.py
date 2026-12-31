"""Model predictive control, as in ../mpc.cc.

At every sample, measure the state, plan 2 s ahead from the last plan, and apply
the first control. A cart moves to 1 m.
"""

import casadi as ca
import numpy as np
import slop

SAMPLE = 0.1


def cart():
  x = ca.SX.sym("x", 2)
  u = ca.SX.sym("u")
  rate = ca.Function("rate", [x, u], [ca.vertcat(x[1], u - 0.2 * x[1]**2)])
  error = ca.Function("error", [x], [ca.vertcat(x[0] - 1.0, 0.3 * x[1])])
  effort = ca.Function("effort", [x, u], [0.1 * u])

  move = slop.StageBuilder(slop.Euclidean(2), num_controls=1)
  move.SetDynamics(slop.Integrate(slop.Casadi(rate), SAMPLE))
  move.AddResidual("error", slop.Casadi(error))
  move.AddResidual("effort", slop.Casadi(effort))
  move.SetControlBounds(slop.Bounds(-1.0, 1.0))
  last = slop.StageBuilder(slop.Euclidean(2), num_controls=0)
  last.AddResidual("error", slop.Casadi(error), slop.LeastSquares(weight=10.0))

  problem = slop.OcpProblem([0.0, 0.0])
  problem.AddStages(move.Build(), 20)
  problem.AddStages(last.Build(), 1)
  return problem


solver = slop.Solver.Create(cart(), slop.presets.InteriorPoint())
guess = solver.MakeTrajectory()
printer = slop.ProgressPrinter()  # Prints the first solve only.
solver.AddObserver(printer)

state = np.zeros(2)  # Of the real cart.
for k in range(40):
  solver.SetInitialState(state)
  # The last plan, multipliers included, is the guess.
  plan = solver.Solve(guess)
  # A real controller would go on with the previous plan, or brake.
  assert plan.status in (slop.SolveStatus.Converged, slop.SolveStatus.Acceptable)
  if k == 0:
    solver.RemoveObserver(printer)
    print("\n  time  position   control  iterations")
  control = plan.solution.control(0)[0]
  print("%6.1f %9.4f %9.4f %11d" %
        (k * SAMPLE, state[0], control, plan.stats.iterations))

  # The real cart has more drag than the model.
  state[0] += SAMPLE * state[1]
  state[1] += SAMPLE * (control - 0.3 * state[1]**2)
  # Every stage of the plan moves one step earlier.
  guess = plan.solution
  guess.ShiftHorizon()

assert abs(state[0] - 1.0) < 0.02
