"""Continuous-time control problems and their transcriptions, in CasADi.

A `Problem` is written once in continuous time. `transcribe` turns it into the
stage functions of the C++ `Stage` class: dynamics, residuals, cost and
constraints at each node, with controls held constant over each step.

Objective: sum over stages of 1/2 |residuals|^2 + cost. Weights are already
inside the residuals.
"""

import dataclasses
from typing import Callable, Optional, Sequence, Union

import casadi as ca
import numpy as np

INF = float('inf')
SCHEMES = ('euler', 'rk4', 'implicit_midpoint', 'lifted_midpoint')


@dataclasses.dataclass
class Problem:
  """minimize  int_0^T running + 1/2 |running_residuals|^2 dt + terminal parts.

  Functions take CasADi vectors and return a list or a vector. `path` holds at
  every node before the last, `state_path(t, x, p)` at every node.
  """
  name: str
  family: str
  nx: int
  nu: int
  horizon: int
  duration: Union[float, Callable]  # A number, or a function of p.
  ode: Callable  # (t, x, u, p) -> dx/dt
  x0: Sequence[float]
  np: int = 0
  running: Optional[Callable] = None  # (t, x, u, p) -> scalar
  running_residuals: Optional[Callable] = None
  terminal: Optional[Callable] = None  # (x, p) -> scalar
  terminal_residuals: Optional[Callable] = None
  path: Optional[Callable] = None
  path_bounds: tuple = ((), ())
  state_path: Optional[Callable] = None
  state_path_bounds: tuple = ((), ())
  terminal_constraint: Optional[Callable] = None  # (x, p) -> vector
  terminal_bounds: tuple = ((), ())
  x_bounds: Optional[tuple] = None
  u_bounds: Optional[tuple] = None
  p_bounds: Optional[tuple] = None
  free: Sequence[int] = ()  # Free entries of the initial state.
  free_bounds: Optional[tuple] = None  # Their bounds, if not x_bounds.
  # Initial guess, as functions of s in [0, 1].
  x_guess: Optional[Callable] = None
  u_guess: Optional[Callable] = None
  p_guess: Sequence[float] = ()
  scheme: str = 'rk4'
  # Running terms are integrated along the scheme's own stages, or taken at
  # the start of each step ('left'), which is cheaper.
  quadrature: str = 'stages'
  # Keep `ode` as one compiled function that the scheme calls, instead of
  # writing it out at every use. Much smaller code for large models.
  compact: bool = False
  dev: bool = False
  feasible: bool = True
  # Another problem with the same solutions, but a different start or form.
  same_as: str = ''
  # Published objective for a trapezoidal grid with `published_horizon` steps.
  published: Optional[float] = None
  published_horizon: int = 0
  source: str = ''
  notes: str = ''

  def total_time(self, p):
    return self.duration(p) if callable(self.duration) else self.duration


def goal(target):
  """Terminal equality x[i] == target[i] for a dict {i: value}."""
  keys = list(target)
  zeros = [0.0] * len(keys)
  return dict(
      terminal_constraint=lambda x, p: [x[i] - target[i] for i in keys],
      terminal_bounds=(zeros, zeros))


def _vec(kind, items):
  if isinstance(items, (list, tuple)):
    return ca.vertcat(*items) if items else kind.zeros(0, 1)
  return items


@dataclasses.dataclass
class StageKind:
  """Stage functions of (k, v) with v = [x, u, p]; expressions in one type."""
  name: str
  nx: int
  nu: int
  k: object
  v: object
  dynamics: object  # None on the last stage.
  residuals: object
  cost: object
  constraints: object
  c_bounds: tuple = ((), ())
  # Functions of the state for more constraints, after `constraints`, with
  # derivatives of their own: anything with `size`, `values(x)`, `jacobian(x)`
  # and `hessian(x, weights)`. For what would be much code written out.
  more: object = None

  @property
  def num_constraints(self):
    return self.constraints.numel() + (self.more.size if self.more else 0)


@dataclasses.dataclass
class Stages:
  """One control problem as numbers: what each stage is, and its bounds."""
  kinds: list = dataclasses.field(default_factory=list)  # Index per stage.
  values: dict = dataclasses.field(default_factory=lambda: {
      key: [] for key in ('x_lower', 'x_upper', 'u_lower', 'u_upper', 'c_lower',
                          'c_upper', 'x_guess', 'u_guess')})

  def add(self, kind, **values):
    """Arguments are the keys of `values`. Bounds left out are infinite."""
    self.kinds.append(kind)
    given = dict(x_lower=-INF, x_upper=INF, u_lower=-INF, u_upper=INF)
    given.update(values)
    for key, out in self.values.items():
      out.append(given[key])

  def data(self, kinds, x0):
    """As bounds_and_guess() returns it, for a fixed initial state."""
    sizes = dict(x=lambda k: k.nx, u=lambda k: k.nu,
                 c=lambda k: k.num_constraints)
    out = {}
    for key, blocks in self.values.items():
      size = sizes[key[0]]
      out[key] = [float(a) for kind, block in zip(self.kinds, blocks)
                  for a in np.broadcast_to(np.asarray(block, float).ravel()
                                           if np.ndim(block) else block,
                                           size(kinds[kind]))]
    x0 = [float(a) for a in x0]
    out['x_guess'][:len(x0)] = x0
    out.update(p_lower=[], p_upper=[], p_guess=[], initial_state=x0,
               initial_free=[0] * len(x0), stage_kind=list(self.kinds))
    return out


@dataclasses.dataclass
class Built:
  """A `Staged` problem, ready to export."""
  kinds: list  # Of StageKind. All have the same number of states.
  instances: list  # Of what Stages.data returns, sharing the kinds.
  # Per kind, (x, u) -> dx/dt of the real system, to check answers with. None
  # for kinds that only come last.
  ode: list
  dt: float


@dataclasses.dataclass
class Staged:
  """A control problem given stage by stage, for models that `Problem` does not
  cover: contacts that come and go, and orientations as states."""
  name: str
  family: str
  build: Callable  # () -> Built. Slow, so it runs only when needed.
  quaternions: Sequence[int] = ()  # Where unit quaternions start in the state.
  num_instances: int = 1  # More than one for a sequence of related solves.
  source: str = ''
  notes: str = ''
  scheme: str = 'staged'
  dev: bool = False
  feasible: bool = True
  same_as: str = ''
  published: Optional[float] = None
  np: int = 0


@dataclasses.dataclass
class Transcribed:
  problem: Problem
  scheme: str
  run: StageKind
  term: StageKind
  num_lifted: int  # Controls added by the scheme, after the problem's own.


def _bounds(pair, n):
  if pair is None:
    return [-INF] * n, [INF] * n
  lo, hi = (list(np.broadcast_to(np.asarray(b, float), n)) for b in pair)
  return lo, hi


def transcribe(pb, scheme=None):
  scheme = scheme or pb.scheme
  assert scheme in SCHEMES, scheme
  nx, nu, npar = pb.nx, pb.nu, pb.np
  compact = pb.compact or scheme == 'implicit_midpoint'
  sym = ca.MX if compact else ca.SX
  lifted = nx if scheme == 'lifted_midpoint' else 0

  k = sym.sym('k')
  v = sym.sym('v', nx + nu + lifted + npar)
  x, u, xm, p = v[:nx], v[nx:nx + nu], v[nx + nu:nx + nu + lifted], v[
      nx + nu + lifted:]
  h = pb.total_time(p) / pb.horizon
  t = k * h

  def compiled(name, function):
    # User functions may only support SX, so MX calls them as functions.
    ts, xs, us, ps = (ca.SX.sym(*a) for a in (
        ('t',), ('x', nx), ('u', nu), ('p', npar)))
    return ca.Function(name, [ts, xs, us, ps],
                       [_vec(ca.SX, function(ts, xs, us, ps))], {'cse': True})

  def user(name, function):
    if function is None:
      return None
    return compiled(name, function) if compact else (
        lambda *args: _vec(sym, function(*args)))

  ode_function = user('ode', pb.ode)
  running = user('running', pb.running)
  running_residuals = user('running_residuals', pb.running_residuals)
  path = user('path', pb.path)
  state_path = user('state_path', pb.state_path and (
      lambda t_, x_, u_, p_: pb.state_path(t_, x_, p_)))

  def ode(t_, x_):
    return ode_function(t_, x_, u, p)

  extra = []
  if scheme == 'euler':
    nodes = [(t, x, 1.0)]
    x_next = x + h * ode(t, x)
  elif scheme == 'rk4':
    k1 = ode(t, x)
    x2 = x + h / 2 * k1
    k2 = ode(t + h / 2, x2)
    x3 = x + h / 2 * k2
    k3 = ode(t + h / 2, x3)
    x4 = x + h * k3
    k4 = ode(t + h, x4)
    x_next = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    nodes = [(t, x, 1 / 6), (t + h / 2, x2, 1 / 3), (t + h / 2, x3, 1 / 3),
             (t + h, x4, 1 / 6)]
  elif scheme == 'lifted_midpoint':
    # The midpoint state is an extra control, tied by an equality.
    extra = [xm - x - h / 2 * ode(t + h / 2, xm)]
    x_next = 2 * xm - x
    nodes = [(t + h / 2, xm, 1.0)]
  else:
    # Solve for the next state here; CasADi differentiates the solution.
    zs, vs, ks = ca.SX.sym('z', nx), ca.SX.sym('v', v.numel()), ca.SX.sym('k')
    us, ps = vs[nx:nx + nu], vs[nx + nu:]
    hs = pb.total_time(ps) / pb.horizon
    f = ode_function(ks * hs + hs / 2, (vs[:nx] + zs) / 2, us, ps)
    gap = ca.Function('gap', [zs, ca.vertcat(vs, ks)], [zs - vs[:nx] - hs * f])
    solve = ca.rootfinder('solve', 'fast_newton', gap, {
        'abstol': 1e-13, 'abstolStep': 1e-13, 'max_iter': 20,
        'error_on_fail': False})
    x_next = solve(x, ca.vertcat(v, k))
    nodes = [(t + h / 2, (x + x_next) / 2, 1.0)]

  if pb.quadrature == 'left' and not lifted:
    nodes = [(t, x, 1.0)]

  residuals, cost = [], sym(0)
  if running_residuals:
    seen = []
    for tn, xn, w in nodes:
      r = running_residuals(tn, xn, u, p)
      for i in range(r.numel()):
        # Merge entries that are the same at every node, such as controls.
        for entry in seen:
          if ca.is_equal(entry[0], r[i], 5):
            entry[1] += w
            break
        else:
          seen.append([r[i], w])
    residuals = [ca.sqrt(h * w) * r for r, w in seen]
  if running:
    for tn, xn, w in nodes:
      cost += h * w * running(tn, xn, u, p)

  constraints, lo, hi = list(extra), [0.0] * (nx if extra else 0), [0.0] * (
      nx if extra else 0)
  if path:
    constraints.append(path(t, x, u, p))
    lo, hi = lo + list(pb.path_bounds[0]), hi + list(pb.path_bounds[1])
  if state_path:
    constraints.append(state_path(t, x, u, p))
    lo += list(pb.state_path_bounds[0])
    hi += list(pb.state_path_bounds[1])

  run = StageKind('run', nx, nu + lifted, k, v, x_next, _vec(sym, residuals),
                  cost if pb.running else None, _vec(sym, constraints),
                  (lo, hi))
  assert run.constraints.numel() == len(lo) == len(hi), pb.name

  k = ca.SX.sym('k')
  v = ca.SX.sym('v', nx + npar)
  x, p = v[:nx], v[nx:]
  constraints, lo, hi = [], [], []
  if pb.state_path:
    constraints.append(
        _vec(ca.SX, pb.state_path(pb.total_time(p) * 1.0, x, p)))
    lo += list(pb.state_path_bounds[0])
    hi += list(pb.state_path_bounds[1])
  if pb.terminal_constraint:
    constraints.append(_vec(ca.SX, pb.terminal_constraint(x, p)))
    lo += list(pb.terminal_bounds[0])
    hi += list(pb.terminal_bounds[1])
  res = _vec(ca.SX, pb.terminal_residuals(x, p)) if pb.terminal_residuals else (
      ca.SX.zeros(0, 1))
  term = StageKind('term', nx, 0, k, v, None, res,
                   pb.terminal(x, p) if pb.terminal else None,
                   _vec(ca.SX, constraints), (lo, hi))
  assert term.constraints.numel() == len(lo) == len(hi), pb.name
  return Transcribed(pb, scheme, run, term, lifted)


def stage_functions(kind, npar):
  """All exported functions of one kind, as CasADi Functions of (k, x, u, p)."""
  k, v = kind.k, kind.v
  sym = type(v)
  nx, nu = kind.nx, kind.nu
  opts = {} if sym is ca.SX else {'always_inline': True}
  outer = {'cse': True}

  out = {}
  args = [sym.sym('k'), sym.sym('x', nx), sym.sym('u', nu), sym.sym('p', npar)]
  vcat = ca.vertcat(*args[1:])

  def export(name, exprs, weight=None):
    ins, call = [k, v], [args[0], vcat]
    full = list(args)
    if weight is not None:
      w = sym.sym('w', weight.numel())
      ins.append(weight)
      call.append(w)
      full.append(w)
    inner = ca.Function('inner', ins, exprs, opts)
    res = inner(*call)
    res = [res] if len(exprs) == 1 else list(res)
    out[name] = ca.Function(f'{kind.name}_{name}', full, res, outer)

  def lower_hessian(scalar):
    return ca.tril(ca.hessian(scalar, v)[0])

  def curvature(name, vector):
    w = sym.sym('weights', vector.numel())
    export(name, [lower_hessian(ca.dot(w, vector))], w)

  if kind.dynamics is not None:
    export('dynamics', [kind.dynamics])
    export('dynamics_jacobian', [kind.dynamics, ca.jacobian(kind.dynamics, v)])
    curvature('dynamics_hessian', kind.dynamics)
  if kind.residuals.numel():
    r = kind.residuals
    export('residuals', [r])
    export('residuals_jacobian', [r, ca.jacobian(r, v)])
    # Second derivatives of the residuals, weighted by their values. Adding
    # J' J gives the exact Hessian, which reference solvers use.
    curvature('residuals_hessian', r)
  if kind.cost is not None:
    export('cost', [kind.cost])
    export('cost_gradient', [kind.cost, ca.densify(ca.gradient(kind.cost, v))])
    export('cost_hessian', [lower_hessian(kind.cost)])
  if kind.more:
    out |= _joined_constraints(kind, args, npar)
  elif kind.constraints.numel():
    c = kind.constraints
    export('constraints', [c])
    export('constraints_jacobian', [c, ca.jacobian(c, v)])
    curvature('constraints_hessian', c)
  # Outputs that hold values rather than matrices must be dense.
  for name, f in out.items():
    if 'hessian' not in name and not f.sparsity_out(0).is_dense():
      ins = [sym.sym(f'a{i}', f.size1_in(i)) for i in range(f.n_in())]
      res = f.call(ins, True, False)
      out[name] = ca.Function(f.name(), ins, [ca.densify(res[0]), *res[1:]], outer)
  return out


def _joined_constraints(kind, args, npar):
  """The constraint functions of a kind that has `more`."""
  k, x, u, p = (ca.MX.sym(n, a.numel()) for n, a in zip('kxup', args))
  v, more = ca.vertcat(x, u, p), kind.more
  own, rest = kind.constraints.numel(), kind.nu + npar
  w = ca.MX.sym('w', own + more.size)
  weights = type(kind.v).sym('weights', own)
  opts = {'cse': True}
  c = ca.Function('c', [kind.k, kind.v], [
      ca.densify(kind.constraints), ca.jacobian(kind.constraints, kind.v)], opts)
  curvature = ca.Function('h', [kind.k, kind.v, weights], [
      ca.tril(ca.hessian(ca.dot(weights, kind.constraints), kind.v)[0])], opts)
  values, slopes = c(k, v)
  values = ca.vertcat(values, more.values(x))
  slopes = ca.vertcat(slopes, ca.horzcat(
      more.jacobian(x), ca.MX(more.size, rest)))
  bends = curvature(k, v, w[:own]) + ca.diagcat(
      ca.tril(more.hessian(x, w[own:])), ca.MX(rest, rest))
  name = f'{kind.name}_constraints'
  return {
      'constraints': ca.Function(name, [k, x, u, p], [values]),
      'constraints_jacobian': ca.Function(
          name + '_jacobian', [k, x, u, p], [values, slopes]),
      'constraints_hessian': ca.Function(
          name + '_hessian', [k, x, u, p, w], [bends])}


def bounds_and_guess(tr):
  """Per-stage numeric data, as a dict of flat lists."""
  pb, n = tr.problem, tr.problem.horizon
  x_lo, x_hi = _bounds(pb.x_bounds, pb.nx)
  u_lo, u_hi = _bounds(pb.u_bounds, pb.nu)
  p_lo, p_hi = _bounds(pb.p_bounds, pb.np)
  x0 = [float(a) for a in pb.x0]
  xg = pb.x_guess or (lambda s: x0)
  ug = pb.u_guess or (lambda s: [0.0] * pb.nu)
  xs = [np.asarray(xg(i / n), float).ravel() for i in range(n + 1)]
  us = [np.broadcast_to(np.asarray(ug(i / n), float), pb.nu) for i in range(n)]
  xs[0] = np.array([
      xs[0][i] if i in pb.free else x0[i] for i in range(pb.nx)])
  first_lo, first_hi = list(x_lo), list(x_hi)
  if pb.free_bounds:
    for j, i in enumerate(pb.free):
      first_lo[i], first_hi[i] = pb.free_bounds[0][j], pb.free_bounds[1][j]
  if tr.num_lifted:
    us = [np.concatenate([u, (a + b) / 2]) for u, a, b in zip(us, xs, xs[1:])]
    u_lo, u_hi = u_lo + [-INF] * pb.nx, u_hi + [INF] * pb.nx
  return dict(
      x_lower=first_lo + x_lo * n, x_upper=first_hi + x_hi * n,
      u_lower=u_lo * n, u_upper=u_hi * n,
      c_lower=list(tr.run.c_bounds[0]) * n + list(tr.term.c_bounds[0]),
      c_upper=list(tr.run.c_bounds[1]) * n + list(tr.term.c_bounds[1]),
      p_lower=p_lo, p_upper=p_hi, initial_state=x0,
      initial_free=[int(i in pb.free) for i in range(pb.nx)],
      x_guess=list(np.concatenate(xs)), u_guess=list(np.concatenate(us)),
      p_guess=[float(a) for a in pb.p_guess])
