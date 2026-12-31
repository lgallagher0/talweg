"""One solver for nonlinear programs, least squares and optimal control.

The names and rules are those of the C++ library, whose headers explain each
part. Describe a problem with NlpBuilder, or with StageBuilder or Phase and an
OcpProblem. Its functions come from CasADi (Casadi) or plain Python (Function).
Then:

    solver = talweg.Solver.Create(problem, talweg.presets.InteriorPoint())
    result = solver.Solve(guess)
    print(result.status, result.solution.x)
"""

from ._functions import Casadi as Casadi
from ._functions import Function as Function
from ._talweg import *
from ._talweg import __version__ as __version__
from ._talweg import presets as presets
