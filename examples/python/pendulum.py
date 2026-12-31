import casadi as ca
import numpy as np
import talweg as tw

# A pendulum. The state x is its angle and speed, the control u a torque.
x, u = ca.SX.sym("x", 2), ca.SX.sym("u")
rate = ca.Function("rate", [x, u], [ca.vertcat(x[1], u - 9.81 * ca.sin(x[0]))])
torque = ca.Function("torque", [x, u], [u])

swing = tw.Phase(tw.Euclidean(2), num_controls=1)
swing.SetRate(tw.Casadi(rate))
swing.AddResidual("torque", tw.Casadi(torque))
swing.SetControlBounds(tw.Bounds(-5.0, 5.0))
goal = tw.StageBuilder(tw.Euclidean(2), num_controls=0)
goal.SetStateBounds(tw.Equal([np.pi, 0.0]))

problem = tw.OcpProblem(initial_state=[0.0, 0.0])
swing.AddStages(tw.Grid(intervals=50, duration=4.0, steps=2), problem)
problem.AddStage(goal.Build())

solver = tw.Solver.Create(problem, tw.presets.InteriorPoint())
solver.AddObserver(tw.ProgressPrinter())
result = solver.Solve(solver.MakeTrajectory())
print("after 2 s: %.3f rad" % result.solution.state(25)[0])
