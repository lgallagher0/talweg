"""A nonlinear program: problem 71 of Hock and Schittkowski, as in ../nlp.cc.

  minimize    x0 x3 (x0 + x1 + x2) + x2
  subject to  x0 x1 x2 x3 >= 25
              x0^2 + x1^2 + x2^2 + x3^2 = 40
              1 <= x <= 5
"""

import casadi as ca
import slop

x = ca.SX.sym("x", 4)
cost = ca.Function("cost", [x], [x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]])
product = ca.Function("product", [x], [x[0] * x[1] * x[2] * x[3]])
sphere = ca.Function("sphere", [x], [ca.sumsqr(x)])

# Terms name the blocks of variables that they depend on. Here there is one.
builder = slop.NlpBuilder()
block = builder.AddVariables(4, slop.Bounds(lower=1.0, upper=5.0))
builder.AddObjective("cost", slop.Casadi(cost), [block])
builder.AddConstraint("product", slop.Casadi(product), slop.Bounds(lower=25.0),
                      [block])
builder.AddConstraint("sphere", slop.Casadi(sphere), slop.Equal(40.0), [block])

# Mistakes in the problem or the config raise an exception here.
solver = slop.Solver.Create(builder.Build(), slop.presets.InteriorPoint())
solver.AddObserver(slop.ProgressPrinter())
result = solver.Solve([1.0, 5.0, 5.0, 1.0])

print("x = (%.4f, %.4f, %.4f, %.4f)" % tuple(result.solution.x))
assert result.status == slop.SolveStatus.Converged
