"""Optimal control in continuous time, as in ../continuous_time.cc.

A pendulum swings up without turning too fast. The equation of motion, the cost
per second and the limit are given once. A grid then says where the solver may
change the torque, and how finely the motion between those moments is computed
and checked.
"""

import casadi as ca
import numpy as np
import talweg as tw

# The state is x = (angle, speed), the control u = (torque).
x = ca.SX.sym("x", 2)
u = ca.SX.sym("u")
pendulum = ca.Function("pendulum", [x, u],
                       [ca.vertcat(x[1], u - 9.81 * ca.sin(x[0]))])
torque = ca.Function("torque", [x, u], [u])

swing = tw.Phase(tw.Euclidean(2), num_controls=1)
swing.SetRate(tw.Casadi(pendulum))
swing.AddResidual("effort", tw.Casadi(torque))
swing.SetStateBounds(tw.Bounds([-np.inf, -5.0], [np.inf, 5.0]))  # The speed.
swing.SetControlBounds(tw.Bounds(-5.0, 5.0))

# The last state is upright and at rest.
goal = tw.StageBuilder(tw.Euclidean(2), num_controls=0)
goal.SetStateBounds(tw.Equal([np.pi, 0.0]))


def solve(name, grid):
  problem = tw.OcpProblem(initial_state=[0.0, 0.0])
  swing.AddStages(grid, problem)
  problem.AddStage(goal.Build())
  solver = tw.Solver.Create(problem, tw.presets.InteriorPoint())
  result = solver.Solve(solver.MakeTrajectory())
  status = result.status.name.lower()
  print(f"{name:<34} {status}, {result.stats.iterations:3} iterations, "
        f"objective {result.objective:.4f}")
  assert result.status == tw.SolveStatus.Converged
  return result


solve("80 torques, 1 step each", tw.Grid(intervals=80, duration=4.0))
solve("20 torques, 4 steps each", tw.Grid(intervals=20, duration=4.0, steps=4))
result = solve("20 torques, 1 step of Radau's",
               tw.Grid(intervals=20, duration=4.0, scheme=tw.Scheme.Radau5))

# Arrays for a plot: the states at the start of each interval, one per row.
angles = np.array([result.solution.state(k) for k in range(21)])[:, 0]
assert np.isclose(angles[-1], np.pi)
