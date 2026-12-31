import casadi as ca
import numpy as np
import slop

# A pendulum. The state x is its angle and speed, the control u a torque.
x, u = ca.SX.sym("x", 2), ca.SX.sym("u")
rate = ca.Function("rate", [x, u], [ca.vertcat(x[1], u - 9.81 * ca.sin(x[0]))])
torque = ca.Function("torque", [x, u], [u])

swing = slop.Phase(slop.Euclidean(2), num_controls=1)
swing.SetRate(slop.Casadi(rate))
swing.AddResidual("torque", slop.Casadi(torque))
swing.SetControlBounds(slop.Bounds(-5.0, 5.0))
goal = slop.StageBuilder(slop.Euclidean(2), num_controls=0)
goal.SetStateBounds(slop.Equal([np.pi, 0.0]))

problem = slop.OcpProblem(initial_state=[0.0, 0.0])
swing.AddStages(slop.Grid(intervals=50, duration=4.0, steps=2), problem)
problem.AddStage(goal.Build())

solver = slop.Solver.Create(problem, slop.presets.InteriorPoint())
solver.AddObserver(slop.ProgressPrinter())
result = solver.Solve(solver.MakeTrajectory())
print("after 2 s: %.3f rad" % result.solution.state(25)[0])
