"""One solver for nonlinear programs, least squares and optimal control.

The names and rules are those of the C++ library, whose headers explain each
part. Describe a problem with NlpBuilder, or with StageBuilder or Phase and an
OcpProblem. Its functions come from CasADi (Casadi) or plain Python (Function).
Then:

    solver = slop.Solver.Create(problem, slop.presets.InteriorPoint())
    result = solver.Solve(guess)
    print(result.status, result.solution.x)

Only C++ has classes of your own for an Nlp, a Stage, a Manifold or a loss,
values shared between the terms of a stage (Share), DetectSparsity, observers of
subproblems, and Solve into an earlier result.
"""

from ._functions import Casadi as Casadi
from ._functions import Function as Function
from ._slop import *
from ._slop import __version__ as __version__
from ._slop import presets as presets
