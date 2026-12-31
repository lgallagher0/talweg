"""Least squares with a robust loss and a constraint, as in ../robust_fit.cc.

Fits y = a exp(-b t) + c to measurements, two of which are wrong. The curve has
to start at 1.
"""

import math

import casadi as ca
import slop

builder = slop.NlpBuilder()
curve = builder.AddVariables(3)  # a, b, c

# Each measurement is a block of residuals with a loss of its own.
p = ca.SX.sym("p", 3)
for i in range(20):
  t = 0.25 * i
  noise = 0.01 * math.sin(37.0 * i)
  outlier = 2.0 if i in (5, 12) else 0.0
  y = 0.8 * math.exp(-1.5 * t) + 0.2 + noise + outlier
  error = ca.Function("error", [p], [p[0] * ca.exp(-p[1] * t) + p[2] - y])
  builder.AddResidual("measurement", slop.Casadi(error), slop.Huber(delta=0.05),
                      [curve])
start = ca.Function("start", [p], [p[0] + p[2]])
builder.AddConstraint("start", slop.Casadi(start), slop.Equal(1.0), [curve])

solver = slop.Solver.Create(builder.Build(), slop.presets.LevenbergMarquardt())
solver.AddObserver(slop.ProgressPrinter())
result = solver.Solve([1.0, 1.0, 0.0])

print("y = %.3f exp(-%.3f t) + %.3f, without noise 0.8, 1.5, 0.2" %
      tuple(curve.In(result.solution.x)))
assert result.status == slop.SolveStatus.Converged
