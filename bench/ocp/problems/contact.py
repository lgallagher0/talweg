"""Contacts that the solver has to find itself.

Forces are controls, and each has a partner that must be zero while it acts: the
gap below a foot, the speed of a slip. Every such pair G >= 0, H >= 0, G H = 0 is a
complementarity condition. At a point that satisfies it no constraint
qualification holds, so solvers that rely on one struggle or fail. Each problem
comes in two forms:

  <name>_relaxed    G H <= t. A case is solved for t = 1, 0.1, ..., 1e-6 and then
                    5e-7, each from the last answer. Instance 8 c + i is case c at
                    level i, so 8 c + 7 is the one that counts.
  <name>_penalty    The sum of all G H, times a weight, joins the cost. Instance c
                    is case c.

Rows of G H <= t are multiplied by 10. A checker that allows 1e-6 on every row then
allows 1e-7 on a product, so that an answer to one level is not one to the next.

A right answer to the penalty form can still have products that are not zero, and
one to the relaxed form reaches t. So Contact.products() gives the true products,
and bench/hard.py judges by them.

Push Box, Push T and Cart Transport are those of the IMPACT solver: see the notice
below. They follow its tasks in formulas, sizes, weights and first guesses, and
check_contact.py compares the two at random points. IMPACT's repository has one
case of each, given on the command line. The other cases here are ours, drawn
around it, and are not those of any paper. States are relative to the goal, which
changes nothing: the first two do not depend on where the plane's axes are, the
third not on where the track begins.

--- IMPACT, github.com/JonasPflaume/IMPACT at a8333bea8d4e:

MIT License. Copyright (c) 2026 Jiayun Li, Dejian Gong, and Georgia Chalvatzaki

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in the
Software without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
and to permit persons to whom the Software is furnished to do so, subject to the
following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN
AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

import dataclasses
import functools
from typing import Callable, Optional, Sequence

import casadi as ca
import numpy as np

import rigid_body as rb
from model import INF, Built, StageKind, Staged, Stages
from problems import whole_body

LEVELS = (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 5e-7)
SCALE = 10.0  # Of the rows with products.


@dataclasses.dataclass
class Contact:
  """A control problem with complementarity pairs, before it gets a form."""
  name: str
  nx: int
  nu: int
  horizon: int
  dt: float
  step: Callable  # (x, u) -> next x.
  ode: Callable  # (x, u) -> dx/dt of the real system.
  pairs: Callable  # (x, u) -> (G, H), lists of the same length.
  cost: Callable  # (x, u) -> residuals of a step.
  final: Callable  # x -> residuals of the last state.
  cases: Sequence  # Initial states.
  penalty: float
  equal: Callable = lambda x, u: []
  positive: Callable = lambda x, u: []
  end: Optional[Callable] = None  # x -> equalities of the last state.
  x_bounds: tuple = (-INF, INF)
  u_bounds: tuple = (-INF, INF)
  guess: Optional[Callable] = None  # (s, x0) -> x. Default: straight to zero.
  u_guess: Sequence[float] = 0.0
  end_positive: Optional[Callable] = None  # x -> what must be positive there.
  quaternions: Sequence[int] = ()
  source: str = ''

  def built(self, relaxed):
    x, u = ca.SX.sym('x', self.nx), ca.SX.sym('u', self.nu)
    first, second = (ca.vertcat(*a) for a in self.pairs(x, u))
    products = first * second
    # Many rows repeat, or are bounds of one control.
    low, high = (np.array(np.broadcast_to(b, self.nu), float)
                 for b in self.u_bounds)
    rows = []
    for row in [*ca.vertsplit(first), *ca.vertsplit(second),
                *map(ca.SX, self.positive(x, u))]:
      if not self._as_bound(row, u, low, high) and not any(
          ca.is_equal(row, other, 20) for other in rows):
        rows.append(row)
    equal = list(map(ca.SX, self.equal(x, u)))
    cost = None if relaxed else self.penalty * ca.sum1(products)
    run = StageKind(
        'run', self.nx, self.nu, ca.SX.sym('k'), ca.vertcat(x, u),
        self.step(x, u), ca.vertcat(*self.cost(x, u)), cost,
        ca.vertcat(*equal, *rows, *([SCALE * products] if relaxed else [])))
    xe = ca.SX.sym('x', self.nx)
    end = ca.vertcat(ca.SX(0, 1), *(self.end(xe) if self.end else []))
    fixed = end.numel()
    if self.end_positive:
      end = ca.vertcat(end, *self.end_positive(xe))
    term = StageKind('term', self.nx, 0, ca.SX.sym('k'), xe, None,
                     ca.vertcat(*self.final(xe)), None, end)
    kinds, count = [run, term], products.numel()
    guess = self.guess or (lambda s, x0: (1 - s) * x0)
    instances = []
    for x0 in self.cases:
      x0 = np.asarray(x0, float)
      for level in LEVELS if relaxed else (None,):
        out = Stages()
        for k in range(self.horizon + 1):
          last = k == self.horizon
          lower = [0.0] * (len(equal) + len(rows))
          upper = [0.0] * len(equal) + [INF] * len(rows)
          if relaxed:
            lower, upper = lower + [-INF] * count, upper + [SCALE * level] * count
          if last:
            lower = [0.0] * end.numel()
            upper = [0.0] * fixed + [INF] * (end.numel() - fixed)
          out.add(int(last), x_lower=self.x_bounds[0], x_upper=self.x_bounds[1],
                  u_lower=[] if last else low, u_upper=[] if last else high,
                  c_lower=lower, c_upper=upper,
                  x_guess=guess(k / self.horizon, x0),
                  u_guess=0.0 if last else self.u_guess)
        instances.append(out.data(kinds, x0))
    ode = self.ode
    if not isinstance(ode, ca.Function):
      ode = ca.Function('ode', [x, u], [self.ode(x, u)])
    return Built(kinds, instances, [ode, None], self.dt)

  @staticmethod
  def _as_bound(row, u, low, high):
    """Turns row >= 0 into a bound if it is a u + b with one entry of u."""
    used = [i for i in range(u.numel()) if ca.depends_on(row, u[i])]
    if len(used) != 1 or len(ca.symvar(row)) != 1:
      return False
    i = used[0]
    slope = ca.jacobian(row, u[i])
    if not slope.is_constant():
      return False
    slope = float(slope)
    offset = float(ca.substitute(row, u[i], 0))
    if slope > 0:
      low[i] = max(low[i], -offset / slope)
    else:
      high[i] = min(high[i], -offset / slope)
    return True

  def forms(self):
    make = lambda suffix, relaxed: Staged(
        f'{self.name}_{suffix}', 'contact', lambda: self.built(relaxed),
        num_instances=len(self.cases) * (len(LEVELS) if relaxed else 1),
        source=self.source, quaternions=self.quaternions)
    return [make('relaxed', True), make('penalty', False)]

  def products(self, flat):
    """All G H, and how far G or H are below zero, of a flat solution."""
    x, u = ca.SX.sym('x', self.nx), ca.SX.sym('u', self.nu)
    f = ca.Function('pairs', [x, u], [ca.vertcat(*a) for a in self.pairs(x, u)])
    width = self.nx + self.nu
    body = flat[:self.horizon * width].reshape(self.horizon, width)
    first, second = f.map(self.horizon)(body[:, :self.nx].T, body[:, self.nx:].T)
    first, second = np.asarray(first), np.asarray(second)
    return np.abs(first * second), -np.minimum(first, second).clip(max=0)


def _euler(dt, rate):
  return lambda x, u: x + dt * ca.vertcat(*rate(x, u))


def _around(first, spread, count=8, seed=0):
  """The given case, and others drawn around it."""
  random = np.random.default_rng(seed)
  first = np.asarray(first, float)
  return [first] + [first + spread * random.uniform(-1, 1, len(first))
                    for _ in range(count - 1)]


def _from_goal(goal):
  """A pose of zero, in the axes of a goal pose."""
  x, y, angle = goal
  c, s = np.cos(angle), np.sin(angle)
  return [-(c * x + s * y), -(-s * x + c * y), -angle]


IMPACT = 'github.com/JonasPflaume/IMPACT (MIT), a8333bea8d4e'


def push_box():
  """A finger pushes a box in the plane, on one side at a time."""
  mass, g, friction, c = 0.1, 9.81, 0.5, 0.5
  a, b, dt = 0.3, 0.4, 0.05  # Half sizes.
  r = np.sqrt(a**2 + b**2)

  def rate(x, u):
    push = 1 / (friction * mass * g)
    along, across = u[3] + u[5], u[2] + u[4]
    cos, sin = ca.cos(x[2]), ca.sin(x[2])
    return [push * (along * cos - across * sin),
            push * (along * sin + across * cos),
            push / (c * r) * (-u[1] * along + u[0] * across)]

  def pairs(x, u):
    # u = [contact point, forces on the four sides].
    cx, cy, f1, f2, f3, f4 = ca.vertsplit(u)
    return [f1, f2, -f3, -f4, f1, f1, f1, f2, f2, -f3], [
        cy + b, cx + a, b - cy, a - cx, f2, -f3, -f4, -f3, -f4, -f4]
  return Contact(
      'push_box', 3, 6, 50, dt, _euler(dt, rate),
      lambda x, u: ca.vertcat(*rate(x, u)), pairs,
      lambda x, u: [np.sqrt(2 * 0.001) * u], lambda x: [np.sqrt(2 * 100) * x],
      _around(_from_goal((0.1, 0.1, 1.0)), np.array([0.2, 0.2, 0.8])),
      penalty=1000.0, source=IMPACT)


def push_t():
  """A finger pushes a T-shaped block, on one of its eight faces at a time."""
  mass, g, friction, c = 0.1, 9.8, 0.4, 0.4
  l, dc, dt = 0.05, 2.6429, 0.05
  r = 2.8 * l

  def rate(x, u):
    push, f = 1 / (friction * mass * g), u[2:10]
    along, across = f[1] + f[3] + f[5] + f[7], f[0] + f[2] + f[4] + f[6]
    cos, sin = ca.cos(x[2]), ca.sin(x[2])
    return [push * (along * cos - across * sin),
            push * (along * sin + across * cos),
            push / (c * r) * (-u[1] * along + u[0] * across)]

  def size(u):
    sign = [-1, -1, 1, -1, 1, 1, 1, 1]
    return [s * u[2 + i] for i, s in enumerate(sign)]

  def pairs(x, u):
    # u = [contact point, 8 forces, v, w]: v - w is where the point is relative
    # to a face, v + w how far.
    f, v, w = size(u), u[10:17], u[17:24]
    d = [v[i] + w[i] for i in range(7)]
    gaps = [(4 - dc) * l - u[1], d[0] + d[1] + d[2] - l,
            d[0] + d[2] + d[3] - 1.5 * l, d[2] + d[3] + d[4] - 3 * l,
            d[3] + d[4] + d[5] - l, d[2] + d[4] + d[5] - 3 * l,
            d[2] + d[5] + d[6] - 1.5 * l, d[1] + d[2] + d[6] - l]
    both = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    return [*ca.vertsplit(v), *f, *(f[i] for i, _ in both)], [
        *ca.vertsplit(w), *gaps, *(f[j] for _, j in both)]

  def equal(x, u):
    cx, cy = u[0], u[1]
    offsets = [cx - 2 * l, cy - (4 - dc) * l, cy - (3 - dc) * l, cx - 0.5 * l,
               cy + dc * l, cx + 0.5 * l, cx + 2 * l]
    return [u[10 + i] - u[17 + i] - o for i, o in enumerate(offsets)]
  return Contact(
      'push_t', 3, 24, 50, dt, _euler(dt, rate),
      lambda x, u: ca.vertcat(*rate(x, u)), pairs,
      lambda x, u: [np.sqrt(2 * 0.01) * u], lambda x: [np.sqrt(2 * 100) * x],
      _around(_from_goal((0.05, 0.05, 1.5708)), np.array([0.05, 0.05, 0.8])),
      equal=equal, positive=lambda x, u: [
          u[0] + 2 * l, 2 * l - u[0], u[1] + dc * l, (4 - dc) * l - u[1]],
      penalty=10000.0, source=IMPACT)


def cart_transport():
  """A cart carries a load that may slide on it, and must not lose it."""
  m1, m2, friction, g, reach, dt = 0.1, 0.2, 0.2, 9.81, 1.0, 0.02
  limit = friction * m1 * g

  def rate(x, u):
    return [x[2], x[3], u[0] / m1, (u[1] - u[0]) / m2]
  return Contact(
      # x = [load, cart, their speeds], u = [friction, drive, v, w], where v - w
      # is the speed of the load on the cart.
      'cart_transport', 4, 4, 300, dt, _euler(dt, rate),
      lambda x, u: ca.vertcat(*rate(x, u)),
      lambda x, u: ([u[2], u[3], u[2]], [u[3], limit - u[0], u[0] + limit]),
      lambda x, u: [np.sqrt(2e-6) * u], lambda x: [np.sqrt(2 * 5000) * x],
      _around([-1, -1, 0, 0], np.array([0.5, 0.5, 0.3, 0.3])),
      equal=lambda x, u: [x[2] - x[3] - u[2] + u[3]],
      positive=lambda x, u: [x[0] - x[1] + reach, reach - x[0] + x[1]],
      guess=lambda s, x0: x0, penalty=5000.0, source=IMPACT)


def cartpole_walls():
  """A cart-pole between two soft walls that its tip can push off. In the manner
  of a problem in the CRISP paper, with numbers of our own."""
  cart, pole, length, g, dt, wall, stiff = 1.0, 0.1, 0.6, 9.81, 0.02, 0.45, 150.0

  def rate(x, u):
    # x = [cart, angle from upright, speeds], u = [drive, wall forces].
    s, c = ca.sin(x[1]), ca.cos(x[1])
    push = u[1] - u[2]  # On the tip.
    # Tip at cart + length sin(angle).
    m = ca.vertcat(ca.horzcat(cart + pole, pole * length * c),
                   ca.horzcat(pole * length * c, pole * length**2))
    f = ca.vertcat(u[0] + push + pole * length * s * x[3]**2,
                   pole * g * length * s + push * length * c)
    det = m[0, 0] * m[1, 1] - m[0, 1]**2
    return [x[2], x[3], (m[1, 1] * f[0] - m[0, 1] * f[1]) / det,
            (m[0, 0] * f[1] - m[0, 1] * f[0]) / det]

  def pairs(x, u):
    tip = x[0] + length * ca.sin(x[1])
    return [u[1], u[2]], [tip + wall + u[1] / stiff, wall - tip + u[2] / stiff]
  return Contact(
      'cartpole_walls', 4, 3, 100, dt, _euler(dt, rate),
      lambda x, u: ca.vertcat(*rate(x, u)), pairs,
      lambda x, u: [np.sqrt(dt) * ca.vertcat(2 * x[0], 3 * x[1], 0.3 * x[2:],
                                             0.05 * u[0])],
      lambda x: [ca.vertcat(5 * x[0], 10 * x[1], 2 * x[2:])],
      _around([0.0, 0.25, 0.0, 1.5], np.array([0.2, 0.15, 0.5, 0.8])),
      u_bounds=([-4, -INF, -INF], [4, INF, INF]), guess=lambda s, x0: x0,
      penalty=1000.0, source='After CRISP (arXiv 2502.01055), our numbers')


def hopper():
  """A body on one springless leg goes one metre ahead and stops. Whether it hops,
  and when, is for the solver to find: friction is Coulomb's, with sliding."""
  body, foot, inertia, g, dt, friction = 3.0, 0.3, 0.12, 9.81, 0.02, 0.8

  def parts(x, u):
    """The next state and what decides about contact, at its end.

    x = [body, angle, leg length, and speeds], u = [hip torque, leg force, normal
    force, friction to either side, slip speed]. A point mass sits at the end of
    the leg.
    """
    q, v = x[:4], x[4:]
    at = lambda p: ca.vertcat(p[0] + p[3] * ca.sin(p[2]),
                              p[1] - p[3] * ca.cos(p[2]))
    slope = ca.vertcat(
        ca.horzcat(1, 0, q[3] * ca.cos(q[2]), ca.sin(q[2])),
        ca.horzcat(0, 1, q[3] * ca.sin(q[2]), -ca.cos(q[2])))
    # d(slope)/dt v.
    turn = ca.vertcat(
        2 * v[3] * v[2] * ca.cos(q[2]) - q[3] * v[2]**2 * ca.sin(q[2]),
        2 * v[3] * v[2] * ca.sin(q[2]) + q[3] * v[2]**2 * ca.cos(q[2]))
    mass = ca.diag(ca.DM([body, body, inertia, 0])) + foot * slope.T @ slope
    ground = 10 * ca.vertcat(u[3] - u[4], u[2])
    force = (ca.vertcat(0, -body * g, 10 * u[0], 100 * u[1])
             + slope.T @ (ground - foot * (turn + ca.DM([0, g]))))
    acc = _solve(mass, force)
    after = v + dt * acc
    return ca.vertcat(q + dt * after, after), at(q + dt * after)[1], (
        slope @ after)[0], ca.vertcat(v, acc)

  def pairs(x, u):
    _, gap, slip, _ = parts(x, u)
    return [u[2], friction * u[2] - u[3] - u[4], u[3], u[4]], [
        gap, u[5], u[5] + slip, u[5] - slip]
  goal = ca.DM([1.0, 0.5, 0, 0.5, 0, 0, 0, 0])
  weight = (body + foot) * g / 10
  starts = [[0, 0.5, 0, 0.5, 0, 0, 0, 0]]
  random = np.random.default_rng(0)
  for _ in range(7):  # Standing, or dropped with some speed.
    drop, lean = random.uniform(0, 0.3), random.uniform(-0.2, 0.2)
    starts.append([0, 0.5 * np.cos(lean) + drop, lean, 0.5,
                   random.uniform(-0.5, 0.5), 0, 0, 0])
  return Contact(
      'hopper', 8, 6, 60, dt, lambda x, u: parts(x, u)[0],
      lambda x, u: parts(x, u)[3], pairs,
      lambda x, u: [np.sqrt(dt) * ca.vertcat(
          0.5 * u[0], 0.5 * u[1], x[2], x[3] - 0.5, 0.1 * x[4:])],
      lambda x: [ca.vertcat(x - goal)], starts,
      end=lambda x: [x - goal], penalty=10.0,
      x_bounds=([-INF, 0.1, -1.2, 0.2] + [-10] * 4,
                [INF, 2.0, 1.2, 0.8] + [10] * 4),
      u_bounds=([-4, -1.5, 0, 0, 0, 0], [4, 1.5, INF, INF, INF, INF]),
      guess=lambda s, x0: (1 - s) * x0 + s * np.asarray(goal).ravel(),
      u_guess=[0, 0.3, weight, 0, 0, 0], source='Our own')


def _solve(a, b):
  """a^-1 b for a positive definite matrix, written out."""
  n, l, d = a.size1(), ca.SX.eye(a.size1()), []
  for j in range(n):
    d.append(a[j, j] - sum(l[j, k]**2 * d[k] for k in range(j)))
    for i in range(j + 1, n):
      l[i, j] = (a[i, j] - sum(l[i, k] * l[j, k] * d[k]
                               for k in range(j))) / d[j]
  y = []
  for i in range(n):
    y.append(b[i] - sum(l[i, k] * y[k] for k in range(i)))
  z = [None] * n
  for i in reversed(range(n)):
    z[i] = y[i] / d[i] - sum(l[k, i] * z[k] for k in range(i + 1, n))
  return ca.vertcat(*z)


@functools.lru_cache(None)
def go2_free():
  """Go2 shifts and turns its stance, with no schedule of contacts: every foot may
  push at any time, if it is on the ground and does not move.

  Forces act over a step from a node where the foot rests, so feet land without an
  impact, as in whole_body.py. No foot slides: a slip that is not zero rules out
  force. The hopper has sliding friction."""
  robot = whole_body.go2()
  nq, nv, feet, dt = robot.nq, robot.nv, whole_body.ALL_FEET, robot.dt
  target = robot.stand
  split = lambda u: (u[:nv + 12], u[nv + 12:])

  def step(x, u):
    v, acc = x[nq:], whole_body.ACC * u[:nv]
    return ca.vertcat(robot.robot.integrate(x[:nq], dt * v + dt**2 / 2 * acc),
                      v + dt * acc)

  def heights(x):
    points = robot.robot.frame_positions(x[:nq])
    return [points[f.frame][2] for f in robot.feet]

  def slips(x):
    moving = robot.robot.frame_velocities(x[:nq], x[nq:])
    return [moving[f.frame][0] for f in robot.feet]

  def pairs(x, u):
    push, slip = split(u)
    normal = [push[nv + 3 * i + 2] for i in feet]
    return normal * 2, heights(x) + ca.vertsplit(slip)

  def equal(x, u):
    tau = robot.dynamics_gap(x, split(u)[0], feet)
    return ca.vertsplit(ca.vertcat(tau[:3], tau[3:6] / robot.height)
                        / robot.weight)

  def positive(x, u):
    push, slip = split(u)
    tau = robot.dynamics_gap(x, push, feet)[6:] / robot.torque
    rows = [*ca.vertsplit(1 - tau), *ca.vertsplit(1 + tau),
            *robot.force_rows(x, push, feet)]
    for i, v in enumerate(slips(x)):
      rows += [slip[i] - v[0], slip[i] + v[0], slip[i] - v[1], slip[i] + v[1]]
    return rows
  pose = robot.pose_cost(target, base=0.5)

  def cost(x, u):
    share = np.zeros(nv + 12)
    share[nv + 2::3] = 0.25
    push, slip = split(u)
    return [np.sqrt(dt) * ca.vertcat(
        *pose(x), 0.03 * push[:nv], 0.3 * (push - share)[nv:], 0.01 * slip)]

  def start(ahead, left, turn):
    x0 = np.concatenate([robot.stand, np.zeros(nv)])
    x0[:2], x0[3:7] = (-ahead, -left), whole_body._yaw(-turn)
    return x0
  random = np.random.default_rng(0)
  cases = [start(0.2, 0.0, 0.0)] + [
      start(*(random.uniform(-1, 1, 3) * [0.25, 0.12, 0.6])) for _ in range(7)]

  def guess(s, x0):
    x = (1 - s) * x0 + s * np.concatenate([target, np.zeros(nv)])
    x[3:7] /= np.linalg.norm(x[3:7])
    return x
  joints = robot.robot.joints
  high = [INF] * 7 + [b.upper for b in joints] + [INF] * 6 + [
      b.speed for b in joints]
  low = [-INF] * 7 + [b.lower for b in joints] + [-INF] * 6 + [
      -b.speed for b in joints]
  hold = np.zeros(nv + 16)
  hold[nv + 2:nv + 12:3] = 0.25
  x, u = ca.MX.sym('x', robot.nx), ca.MX.sym('u', nv + 16)
  ode = ca.Function('ode', [x, u], [robot.ode(feet)(x, u[:nv + 12])])
  return Contact(
      'go2_free', robot.nx, nv + 16, 45, dt, step, ode, pairs, cost,
      lambda x: [3 * ca.vertcat(*pose(x))], cases, penalty=100.0, equal=equal,
      positive=positive, end=lambda x: [
          x[:2], rb.rotation_error(x[3:7], ca.DM(target[3:7]))[2], x[nq:]],
      end_positive=heights, x_bounds=(low, high),
      u_bounds=([-INF] * (nv + 12) + [0.0] * 4,
                [INF] * nv + [INF, INF, robot.max_force] * 4 + [INF] * 4),
      guess=guess, u_guess=hold, quaternions=(3,),
      source='Unitree Go2 (MPL-2.0), example-robot-data')


PROBLEMS = (push_box, push_t, cart_transport, cartpole_walls, hopper, go2_free)

ALL = [lambda make=make: make().forms() for make in PROBLEMS]
