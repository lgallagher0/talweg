"""Functions from CasADi and from plain Python, as terms of a problem."""

import inspect

import numpy as np

from . import _talweg


def Casadi(function):
  """Makes a term of a casadi.Function, with exact first and second derivatives.

  For a stage it is a function of (x), (x, u) or (x, u, p): the state, the
  controls and the parameters. For an NlpBuilder it has one input for each block
  of variables. It has one output, a vector:

      x, u = casadi.SX.sym("x", 2), casadi.SX.sym("u")
      rate = casadi.Function("rate", [x, u], [casadi.vertcat(x[1], u - x[0])])
      stage.SetDynamics(talweg.Integrate(talweg.Casadi(rate), 0.05))

  On a manifold it gets the coordinates of points, such as the four numbers of a
  quaternion, as with Autodiff in C++. Where CasADi fails to evaluate it, it
  counts as undefined, and the solver shortens the step.
  """
  import casadi

  if not isinstance(function, casadi.Function):
    raise TypeError(f"Casadi needs a casadi.Function, not {type(function)}")
  if function.n_out() != 1 or 1 not in function.size_out(0):
    raise ValueError(f"{function.name()} needs one output, a vector")
  # Every input and output has all its entries, one after the other.
  sizes = [function.numel_in(i) for i in range(function.n_in())]
  size = function.numel_out(0)
  symbol = (casadi.SX if function.is_a("SXFunction") else casadi.MX).sym
  z = symbol("z", sum(sizes))
  weights = symbol("weights", size)
  offsets = np.cumsum([0, *sizes])
  inputs = [casadi.reshape(z[int(offsets[i]):int(offsets[i + 1])],
                           *function.size_in(i)) for i in range(len(sizes))]
  value = casadi.densify(casadi.vec(function(*inputs)))

  z_array, weights_array = np.zeros(sum(sizes)), np.zeros(size)

  def compiled(kind, matrix):
    """(call, what it writes, and the row and column of each number there)."""
    f = casadi.Function(f"{function.name()}_{kind}", [z, weights], [matrix])
    rows, cols = matrix.sparsity().get_triplet()
    out = np.zeros(len(rows))
    buffer, call = f.buffer()
    buffer.set_arg(0, memoryview(z_array))
    buffer.set_arg(1, memoryview(weights_array))
    buffer.set_res(0, memoryview(out))
    call.keep = buffer, f
    return call, out, np.array(rows, np.int64), np.array(cols, np.int64)

  def hessian():
    full, _ = casadi.hessian(casadi.dot(weights, value), z)
    return compiled("hessian", casadi.tril(full))

  return _talweg._casadi_term(
      function.name(), sizes, z_array, weights_array,
      compiled("value", value), compiled("jacobian", casadi.jacobian(value, z)),
      hessian)


def Function(size, function, jacobian=None, hessian=None):
  """Makes a term of a plain Python function with `size` results.

  All arguments and results are numpy arrays. This is slow, as Python runs for
  every stage of every iteration: use it to try things out.

      def distance(x, u): return np.hypot(x[0], x[1])
      def slope(x, u): return [x[0] / distance(x, u), x[1] / distance(x, u), 0]
      stage.AddConstraint("obstacle", talweg.Function(1, distance, slope),
                          talweg.Bounds(lower=1.0))

  function(...)            gets the same arguments as in Casadi: as many of x, u
                           and p as it takes, or one for each block. Arguments
                           with a default are left alone.
  jacobian(...)            returns `size` rows, with a column for each entry of
                           the arguments, in order. Finite differences if None.
  hessian(..., weights)    returns the square matrix sum_i weights[i] *
                           Hessian(result i), of which the lower triangle is
                           read. If None, finite differences of the Jacobian, or
                           Gauss-Newton for residuals.

  Derivatives are by the coordinates of points. talweg.CheckDerivatives finds
  mistakes in them. NaN means "undefined here", and the solver then shortens the
  step. An exception ends the solve and reaches the caller of Solve.
  """
  parameters = inspect.signature(function).parameters.values()
  if any(p.kind is p.VAR_POSITIONAL for p in parameters):
    num_inputs = -1
  else:
    num_inputs = sum(p.default is p.empty and p.kind in
                     (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                     for p in parameters)
  return _talweg._plain_term(size, num_inputs, function, jacobian, hessian)
