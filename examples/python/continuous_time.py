"""Optimal control in continuous time, as in ../continuous_time.cc.

A pendulum swings up without turning too fast. The equation of motion, the cost
per second and the limit are given once. A grid then says where the solver may
change the torque, and how finely the motion between those moments is computed
and checked.
"""

import casadi as ca
import numpy as np
import slop

# The state is x = (angle, speed), the control u = (torque).
x = ca.SX.sym("x", 2)
u = ca.SX.sym("u")
pendulum = ca.Function("pendulum", [x, u],
                       [ca.vertcat(x[1], u - 9.81 * ca.sin(x[0]))])
torque = ca.Function("torque", [x, u], [u])

swing = slop.Phase(slop.Euclidean(2), num_controls=1)
swing.SetRate(slop.Casadi(pendulum))
swing.AddResidual("effort", slop.Casadi(torque))
swing.SetStateBounds(slop.Bounds([-np.inf, -5.0], [np.inf, 5.0]))  # The speed.
swing.SetControlBounds(slop.Bounds(-5.0, 5.0))

# The last state is upright and at rest.
goal = slop.StageBuilder(slop.Euclidean(2), num_controls=0)
goal.SetStateBounds(slop.Equal([np.pi, 0.0]))


def solve(name, grid):
  problem = slop.OcpProblem(initial_state=[0.0, 0.0])
  swing.AddStages(grid, problem)
  problem.AddStage(goal.Build())
  solver = slop.Solver.Create(problem, slop.presets.InteriorPoint())
  result = solver.Solve(solver.MakeTrajectory())
  status = result.status.name.lower()
  print(f"{name:<34} {status}, {result.stats.iterations:3} iterations, "
        f"objective {result.objective:.4f}")
  assert result.status == slop.SolveStatus.Converged
  return result


solve("80 torques, 1 step each", slop.Grid(intervals=80, duration=4.0))
solve("20 torques, 4 steps each", slop.Grid(intervals=20, duration=4.0, steps=4))
result = solve("20 torques, 1 step of Radau's",
               slop.Grid(intervals=20, duration=4.0, scheme=slop.Scheme.Radau5))

# Arrays for a plot: the states at the start of each interval, one per row.
angles = np.array([result.solution.state(k) for k in range(21)])[:, 0]
assert np.isclose(angles[-1], np.pi)
