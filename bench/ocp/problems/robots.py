"""Swing-ups, obstacle avoidance and robot arms.

`acrobot`, `cartpole_weak`, `quadpendulum` and `quadpendulum_margin` follow the
trajax problems in joaospinto/sip_examples (MIT licence, Joao Sousa-Pinto),
including their explicit Euler grid.
"""

import casadi as ca
import numpy as np

from model import INF, Problem, goal

PI = np.pi
G = 9.81


def _lerp(a, b):
  a, b = np.asarray(a, float), np.asarray(b, float)
  return lambda s: a + s * (b - a)


def _discrete(cost, dt):
  """A cost given per step, as an integrand."""
  return lambda t, x, u, p: cost(x, u, p) / dt


# Swing-ups.


def pendulum(name='pendulum', horizon=80, duration=4.0, limit=5.0, **kwargs):
  kwargs.setdefault('dev', name == 'pendulum')
  kwargs.setdefault('family', 'swingup')
  end = kwargs.pop('end', goal({0: PI, 1: 0.0}))
  return Problem(
      name=name, nx=2, nu=1, horizon=horizon, duration=duration,
      ode=lambda t, x, u, p: [x[1], u[0] - G * ca.sin(x[0])], x0=[0.0, 0.0],
      running_residuals=lambda t, x, u, p: [u[0]], u_bounds=(-limit, limit),
      **end, **kwargs)


def cartpole_ode(cart, pole, length):
  # Kelly's cart-pole (SIAM Review, 2017): x = [position, angle, rates].
  def ode(t, x, u, p):
    s, c = ca.sin(x[1]), ca.cos(x[1])
    den = cart + pole * s**2
    acc = (length * pole * s * x[3]**2 + u[0] + pole * G * c * s) / den
    rot = -(length * pole * c * s * x[3]**2 + u[0] * c
            + (cart + pole) * G * s) / (length * den)
    return [x[2], x[3], acc, rot]
  return ode


def cartpole(name='cartpole', **kwargs):
  end = [1.0, PI, 0.0, 0.0]
  args = dict(
      family='swingup', nx=4, nu=1, horizon=100, duration=2.0,
      ode=cartpole_ode(1.0, 0.3, 0.5), x0=[0.0] * 4,
      # Kelly minimizes the integral of u^2.
      running_residuals=lambda t, x, u, p: [np.sqrt(2) * u[0]],
      **goal(dict(enumerate(end))), x_bounds=([-2, -INF, -INF, -INF],
                                              [2, INF, INF, INF]),
      u_bounds=(-20, 20), x_guess=_lerp([0.0] * 4, end), dev=name == 'cartpole')
  args.update(kwargs)
  return Problem(name, **args)


def cartpole_weak():
  end = np.array([0.0, PI, 0.0, 0.0])

  def residuals(t, x, u, p):
    s = np.sqrt(2 / 0.1)
    return [*(s * np.sqrt(0.1) * (x[i] - end[i]) for i in range(4)),
            s * 0.1 * u[0]]
  start = [0.0, 0.2, 0.0, -0.1]
  return Problem(
      'cartpole_weak', 'swingup', 4, 1, 50, 5.0, cartpole_ode(10.0, 1.0, 0.5),
      start, running_residuals=residuals,
      terminal_residuals=lambda x, p: np.sqrt(2000.0) * (x - end),
      **goal(dict(enumerate(end))), u_bounds=(-5, 5),
      x_guess=_lerp(start, end), scheme='euler', source='sip_examples')


def acrobot():
  end = np.array([PI, 0.0, 0.0, 0.0])

  def ode(t, x, u, p):
    g, lc, inertia = 9.8, 0.5, 1.0
    c2, s2 = ca.cos(x[1]), ca.sin(x[1])
    d1 = lc**2 + (1 + lc**2 + 2 * lc * c2) + 2 * inertia
    d2 = lc**2 + lc * c2 + inertia
    phi2 = lc * g * ca.sin(x[0] + x[1])
    phi1 = (-lc * x[3]**2 * s2 - 2 * lc * x[3] * x[2] * s2
            + (lc + 1) * g * ca.sin(x[0]) + phi2)
    dd2 = (u[0] + d2 / d1 * phi1 - lc * x[2]**2 * s2 - phi2) / (
        lc**2 + inertia - d2**2 / d1)
    return [x[2], x[3], -(d2 * dd2 + phi1) / d1, dd2]

  def residuals(t, x, u, p):
    s = np.sqrt(1 / 0.1)
    return [*(s * np.sqrt(0.1) * (x[i] - end[i]) for i in range(4)),
            s * 0.1 * u[0]]
  return Problem(
      'acrobot', 'swingup', 4, 1, 50, 5.0, ode, [0.0] * 4,
      running_residuals=residuals,
      terminal_residuals=lambda x, p: np.sqrt(1000.0) * (x - end),
      scheme='euler', source='sip_examples')


def acrobot_torque():
  base = acrobot()
  end = [PI, 0.0, 0.0, 0.0]
  return Problem(
      'acrobot_torque', 'swingup', 4, 1, 120, 6.0, base.ode, [0.0] * 4,
      running_residuals=lambda t, x, u, p: [u[0]], u_bounds=(-8, 8),
      **goal(dict(enumerate(end))), x_guess=_lerp([0.0] * 4, end))


# Obstacle avoidance.


def _outside(px, py, circles, margin=0.0):
  return [(px - cx)**2 + (py - cy)**2 - (r + margin)**2 for cx, cy, r in circles]


def car_obstacles(name='car_obstacles', **kwargs):
  circles = [(1.0, 0.9, 0.5), (2.0, 2.2, 0.6), (3.1, 2.4, 0.45)]
  end = [4.0, 4.0, 0.0, 0.0]
  args = dict(
      family='obstacles', nx=4, nu=2, horizon=60, duration=6.0,
      # x = [px, py, heading, speed], u = [turn rate, acceleration].
      ode=lambda t, x, u, p: [
          x[3] * ca.cos(x[2]), x[3] * ca.sin(x[2]), u[0], u[1]],
      x0=[0.0] * 4,
      running_residuals=lambda t, x, u, p: [u[0], u[1], 0.1 * x[3]],
      state_path=lambda t, x, p: _outside(x[0], x[1], circles),
      state_path_bounds=([0.0] * 3, [INF] * 3), **goal(dict(enumerate(end))),
      x_bounds=([-INF, -INF, -INF, -0.5], [INF, INF, INF, 1.5]),
      u_bounds=([-1.5, -1.0], [1.5, 1.0]),
      x_guess=lambda s: [4 * s, 4 * s, PI / 4, 0.5], dev=name == 'car_obstacles')
  args.update(kwargs)
  return Problem(name, **args)


def quadrotor2d_obstacles():
  m, inertia, arm = 0.5, 0.0023, 0.175
  circles = [(1.0, 0.3, 0.5), (2.2, 1.4, 0.5), (2.6, -0.4, 0.5)]
  end = [4.0, 1.0, 0.0, 0.0, 0.0, 0.0]
  hover = m * G / 2
  return Problem(
      'quadrotor2d_obstacles', 'obstacles', 6, 2, 100, 3.0,
      lambda t, x, u, p: [
          x[3], x[4], x[5], -(u[0] + u[1]) * ca.sin(x[2]) / m,
          (u[0] + u[1]) * ca.cos(x[2]) / m - G, arm * (u[0] - u[1]) / inertia],
      [0.0] * 6,
      running_residuals=lambda t, x, u, p: [
          u[0] - hover, u[1] - hover, 0.1 * x[5]],
      state_path=lambda t, x, p: _outside(x[0], x[1], circles, 0.15),
      state_path_bounds=([0.0] * 3, [INF] * 3), **goal(dict(enumerate(end))),
      x_bounds=([-INF, -INF, -1.2, -INF, -INF, -INF],
                [INF, INF, 1.2, INF, INF, INF]),
      u_bounds=(0.0, 3 * hover), x_guess=_lerp([0.0] * 6, end),
      u_guess=lambda s: [hover, hover])


def spheres3d(name='spheres3d', seed=3, count=12, **kwargs):
  rng = np.random.default_rng(seed)
  centers = np.column_stack(
      [rng.uniform(1.0, 9.0, count), rng.uniform(-1.5, 1.5, (count, 2))])
  radii = rng.uniform(0.5, 0.9, count)
  end = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  args = dict(
      family='obstacles', nx=6, nu=3, horizon=60, duration=6.0,
      ode=lambda t, x, u, p: [x[3], x[4], x[5], u[0], u[1], u[2]],
      x0=[0.0] * 6, running_residuals=lambda t, x, u, p: [u[0], u[1], u[2]],
      state_path=lambda t, x, p: [
          sum((x[j] - c[j])**2 for j in range(3)) - r**2
          for c, r in zip(centers, radii)],
      state_path_bounds=([0.0] * count, [INF] * count),
      **goal(dict(enumerate(end))), u_bounds=(-4, 4),
      # Bowed, so the guess does not sit on a line of symmetry.
      x_guess=lambda s: [10 * s, np.sin(PI * s), 0.5 * np.sin(PI * s), 1.7, 0, 0])
  args.update(kwargs)
  return Problem(name, **args)


def parking():
  # Reverse parallel parking with free final time and bounded steering.
  wheelbase = 0.5
  end = [0.0, -1.0, 0.0, 0.0, 0.0]
  return Problem(
      'parking', 'obstacles', 5, 2, 80, lambda p: p[0],
      # x = [px, py, heading, speed, steering], u = [acceleration, steer rate].
      lambda t, x, u, p: [
          x[3] * ca.cos(x[2]), x[3] * ca.sin(x[2]),
          x[3] * ca.tan(x[4]) / wheelbase, u[0], u[1]],
      [1.5, 0.0, 0.0, 0.0, 0.0], np=1,
      running_residuals=lambda t, x, u, p: [0.3 * u[0], 0.3 * u[1]],
      terminal=lambda x, p: p[0], **goal(dict(enumerate(end))),
      state_path=lambda t, x, p: _outside(x[0], x[1], [(1.3, -1.0, 0.6)]),
      state_path_bounds=([0.0], [INF]),
      x_bounds=([-INF, -INF, -INF, -1.0, -0.7], [INF, INF, INF, 1.0, 0.7]),
      u_bounds=(-2, 2), p_bounds=(0.5, 30.0),
      x_guess=_lerp([1.5, 0, 0, 0, 0], end), p_guess=[5.0])


def quadpendulum(with_margin=False):
  mass, l_quad, j_quad, fric = 0.486, 0.25, 0.00383, 0.01
  mp, lp, dt = 0.2 * mass, 2 * l_quad, 0.025
  hover = 0.5 * (mass + mp) * G
  circles = [(-1.0, 0.5, 0.5), (0.75, -1.0, 0.75), (-2.0, -1.0, 0.5),
             (2.0, 1.0, 0.5)]
  start = [-2.5, 1.5, 0, 0, 0, 0, 0, 0]
  end = np.array([3.0, -1.5, 0, PI, 0, 0, 0, 0])
  weights = np.sqrt([10.0, 10.0, 1, 1, 1, 1, 1, 1]) * np.sqrt(5.0)
  offsets = [(0, 0, 0.05), (0, 0.15, 1.0), (-1, 0.3, 0.3), (1, 0.3, 0.3)]

  def ode(t, x, u, p):
    th, phi, om, dphi = x[2], x[3], x[6], x[7]
    s, c, ml = ca.sin(phi), ca.cos(phi), mp * lp
    total, thrust = mass + mp, u[0] + u[1]
    torque = -fric * (dphi - om)
    # Horizontal, vertical and pole equations; eliminate the accelerations.
    fx = -thrust * ca.sin(th) + ml * s * dphi**2
    fy = thrust * ca.cos(th) - total * G - ml * c * dphi**2
    fp = torque - ml * G * s
    ddphi = (fp - ml * (c * fx + s * fy) / total) / (
        ml * lp - ml**2 / total)
    return [
        x[4], x[5], om, dphi, (fx - ml * c * ddphi) / total,
        (fy - ml * s * ddphi) / total,
        ((u[0] - u[1]) * l_quad - torque) / j_quad, ddphi]

  def cost(x, u, p):
    pos = sum((x[i] - end[i])**2 for i in range(3)) + 1 + ca.cos(x[3])
    return 0.5 * (0.01 * pos
                  + 0.05 * ((u[0] - hover)**2 + (u[1] - hover)**2))

  def clear(t, x, p):
    margin = p[0] if with_margin else 0.0
    c, s = ca.cos(x[2]), ca.sin(x[2])
    balls = [(x[0] + l_quad * (c * a - s * b), x[1] + l_quad * (s * a + c * b),
              l_quad * r) for a, b, r in offsets]
    tip = (x[0] + lp * ca.sin(x[3]), x[1] - lp * ca.cos(x[3]))
    balls.append((*tip, 0.1 * l_quad))
    out = []
    for bx, by, r in balls:
      out += [bx + 4 - r, by + 2 - r, 4 - bx - r, 2 - by - r]
    for cx, cy, r in circles:
      out += [(bx - cx)**2 + (by - cy)**2 - (r + br + margin)**2
              for bx, by, br in balls]
      # Distance to the pole, a clipped projection. Not smooth everywhere.
      dx, dy = tip[0] - x[0], tip[1] - x[1]
      a = ((cx - x[0]) * dx + (cy - x[1]) * dy) / lp**2
      a = ca.fmin(1, ca.fmax(0, a))
      out.append((x[0] + a * dx - cx)**2 + (x[1] + a * dy - cy)**2
                 - (r + margin)**2)
    return out

  rows = 5 * 4 + 4 * 6
  return Problem(
      'quadpendulum_margin' if with_margin else 'quadpendulum', 'obstacles', 8,
      2, 200, 200 * dt, ode, start, np=int(with_margin),
      running=_discrete(cost, dt),
      terminal_residuals=lambda x, p: weights * (x - end),
      terminal=(lambda x, p: -10 * p[0]) if with_margin else None,
      state_path=clear, state_path_bounds=([0.0] * rows, [INF] * rows),
      **goal(dict(enumerate(end))),
      x_bounds=([-INF, -INF, -0.75 * PI] + [-INF] * 5,
                [INF, INF, 0.75 * PI] + [INF] * 5),
      u_bounds=(0.1 * mass * G, 3 * mass * G),
      p_guess=[0.0] if with_margin else [], x_guess=_lerp(start, end),
      u_guess=lambda s: [hover, hover], scheme='euler', source='sip_examples')


# Arms.


def _rot(axis, q):
  c, s = ca.cos(q), ca.sin(q)
  if axis == 'z':
    return ca.vertcat(ca.horzcat(c, -s, 0), ca.horzcat(s, c, 0),
                      ca.horzcat(0, 0, 1))
  if axis == 'y':
    return ca.vertcat(ca.horzcat(c, 0, s), ca.horzcat(0, 1, 0),
                      ca.horzcat(-s, 0, c))
  return ca.vertcat(ca.horzcat(1, 0, 0), ca.horzcat(0, c, -s),
                    ca.horzcat(0, s, c))


_AXES = {'x': [1.0, 0, 0], 'y': [0, 1.0, 0], 'z': [0, 0, 1.0]}


class Arm:
  """A serial chain of revolute joints.

  Joint i turns about `axes[i]` of its own frame, whose origin sits at
  `offsets[i]` in the previous link. Each link has a mass, a centre of mass
  and diagonal inertia about it. `armature` is the inertia of each motor seen
  through its gears, which dominates at the wrist.
  """

  def __init__(self, axes, offsets, masses, coms, inertias, tool, limits,
               armature):
    self.n = len(axes)
    self.axes, self.offsets, self.tool = axes, offsets, tool
    self.masses, self.coms, self.inertias = masses, coms, inertias
    self.limits = np.asarray(limits, float)  # Torque limits.
    self.armature = armature

  def positions(self, q):
    """World positions of every joint origin, then the tool."""
    rot, pos, out = ca.SX.eye(3), ca.SX.zeros(3), []
    for i in range(self.n):
      pos = pos + rot @ ca.DM(self.offsets[i])
      out.append(pos)
      rot = rot @ _rot(self.axes[i], q[i])
    return out + [pos + rot @ ca.DM(self.tool)]

  def _bias_and_mass(self, q, qd):
    """Joint torques at zero acceleration, and the mass matrix.

    Newton-Euler in link frames for the bias; composite bodies for the mass
    matrix.
    """
    n = self.n
    axis = [ca.DM(_AXES[a]) for a in self.axes]
    rots = [_rot(self.axes[i], q[i]) for i in range(n)]
    w, dw, acc = ca.SX.zeros(3), ca.SX.zeros(3), ca.SX([0, 0, G])
    forces, moments = [], []
    for i in range(n):
      off = ca.DM(self.offsets[i])
      acc = rots[i].T @ (
          acc + ca.cross(dw, off) + ca.cross(w, ca.cross(w, off)))
      w_up = rots[i].T @ w
      dw = rots[i].T @ dw + ca.cross(w_up, axis[i] * qd[i])
      w = w_up + axis[i] * qd[i]
      com, inertia = ca.DM(self.coms[i]), ca.diag(ca.DM(self.inertias[i]))
      a_com = acc + ca.cross(dw, com) + ca.cross(w, ca.cross(w, com))
      forces.append(self.masses[i] * a_com)
      moments.append(inertia @ dw + ca.cross(w, inertia @ w))
    bias = [None] * n
    f, m = ca.SX.zeros(3), ca.SX.zeros(3)
    for i in reversed(range(n)):
      if i + 1 < n:
        f_up = rots[i + 1] @ f
        m = rots[i + 1] @ m + ca.cross(ca.DM(self.offsets[i + 1]), f_up)
        f = f_up
      f = f + forces[i]
      m = m + moments[i] + ca.cross(ca.DM(self.coms[i]), forces[i])
      bias[i] = ca.dot(axis[i], m)

    # Composite mass, first moment and inertia about the joint origin.
    def skew2(r):
      return ca.dot(r, r) * ca.DM.eye(3) - r @ r.T
    mass_matrix = ca.SX.zeros(n, n)
    comp_m, comp_h, comp_i = 0.0, ca.SX.zeros(3), ca.SX.zeros(3, 3)
    for i in reversed(range(n)):
      if i + 1 < n:
        off, r = ca.DM(self.offsets[i + 1]), rots[i + 1]
        h_up = r @ comp_h
        cross_term = (2 * ca.dot(off, h_up) * ca.DM.eye(3) - off @ h_up.T
                      - h_up @ off.T)
        comp_i = r @ comp_i @ r.T + cross_term + comp_m * skew2(off)
        comp_h = h_up + comp_m * off
      com = ca.DM(self.coms[i])
      comp_i = comp_i + ca.diag(ca.DM(self.inertias[i])) + (
          self.masses[i] * skew2(com))
      comp_h = comp_h + self.masses[i] * com
      comp_m = comp_m + self.masses[i]
      moment = comp_i @ axis[i]
      force = ca.cross(axis[i], comp_h)
      mass_matrix[i, i] = ca.dot(axis[i], moment)
      for j in reversed(range(i)):
        force = rots[j + 1] @ force
        moment = rots[j + 1] @ moment + ca.cross(ca.DM(self.offsets[j + 1]),
                                                 force)
        mass_matrix[i, j] = mass_matrix[j, i] = ca.dot(axis[j], moment)
    return ca.vertcat(*bias), mass_matrix

  def forward_dynamics(self, q, qd, tau):
    """Accelerations, by a Cholesky (L D L') solve written out."""
    n = self.n
    bias, a = self._bias_and_mass(q, qd)
    a = a + ca.diag(ca.DM(self.armature))
    low, d = ca.SX.eye(n), [None] * n
    for j in range(n):
      d[j] = a[j, j] - sum(low[j, k]**2 * d[k] for k in range(j))
      for i in range(j + 1, n):
        low[i, j] = (a[i, j] - sum(
            low[i, k] * low[j, k] * d[k] for k in range(j))) / d[j]
    y = [None] * n
    for i in range(n):
      y[i] = tau[i] - bias[i] - sum(low[i, k] * y[k] for k in range(i))
    z = [None] * n
    for i in reversed(range(n)):
      z[i] = y[i] / d[i] - sum(low[k, i] * z[k] for k in range(i + 1, n))
    return ca.vertcat(*z)


def ur5():
  # Link lengths and masses of a UR5; inertias are those of plain cylinders.
  return Arm(
      axes='zyyyzy',
      offsets=[(0, 0, 0.0892), (0, 0.1359, 0), (0, -0.1197, 0.425),
               (0, 0, 0.3923), (0, 0.093, 0), (0, 0, 0.0947)],
      masses=[3.7, 8.393, 2.275, 1.219, 1.219, 0.1879],
      coms=[(0, 0.03, 0), (0, 0, 0.2125), (0, 0, 0.196), (0, 0.07, 0),
            (0, 0, 0.07), (0, 0.04, 0)],
      inertias=[(0.0103, 0.0103, 0.0067), (0.1339, 0.1339, 0.0151),
                (0.0312, 0.0312, 0.0041), (0.0026, 0.0026, 0.0022),
                (0.0026, 0.0026, 0.0022), (0.0001, 0.0001, 0.0001)],
      tool=(0, 0.0823, 0), limits=[150, 150, 150, 28, 28, 28],
      armature=[0.5, 0.5, 0.5, 0.1, 0.1, 0.1])


def iiwa():
  # Joint spacing and approximate masses of a KUKA iiwa 14.
  return Arm(
      axes='zyzyzyz',
      offsets=[(0, 0, 0.1575), (0, 0, 0.2025), (0, 0, 0.2045), (0, 0, 0.2155),
               (0, 0, 0.1845), (0, 0, 0.2155), (0, 0, 0.081)],
      masses=[5.76, 6.35, 3.5, 3.5, 3.5, 1.8, 1.2],
      coms=[(0, -0.03, 0.12), (0, 0.042, 0.059), (0, 0.03, 0.13),
            (0, 0.034, 0.067), (0, 0.021, 0.076), (0, 0.0004, 0.0006),
            (0, 0, 0.02)],
      inertias=[(0.033, 0.0333, 0.0123), (0.0305, 0.0304, 0.011),
                (0.025, 0.0238, 0.0076), (0.017, 0.0164, 0.006),
                (0.01, 0.0087, 0.00449), (0.0049, 0.0047, 0.0036),
                (0.001, 0.001, 0.001)],
      tool=(0, 0, 0.12), limits=[320, 320, 176, 176, 110, 40, 40],
      armature=[0.5, 0.5, 0.3, 0.3, 0.2, 0.1, 0.1])


def _numeric_tool(arm):
  q = ca.SX.sym('q', arm.n)
  return ca.Function('tool', [q], [arm.positions(q)[-1]])


def arm_reach(name, arm, home, seed, horizon=75, duration=1.5, obstacle=False,
              reach=1.0, **kwargs):
  """Reach a random reachable hand position at rest, with little effort.

  Torque limits are half the rated ones, so some targets saturate them.
  """
  n, home = arm.n, np.asarray(home, float)
  rng = np.random.default_rng(seed)
  tool = _numeric_tool(arm)
  while True:
    q_target = home + reach * rng.uniform(-1.0, 1.0, n)
    target = np.asarray(tool(q_target)).ravel()
    if target[2] > 0.15 and np.hypot(target[0], target[1]) > 0.25:
      break
  limits = 0.5 * arm.limits
  q = ca.SX.sym('q', n)
  hold = np.asarray(ca.Function('g', [q], [arm._bias_and_mass(
      q, ca.SX.zeros(n))[0]])(home)).ravel()
  start_tool = np.asarray(tool(home)).ravel()
  ball = (start_tool + target) / 2 + [0, 0, 0.02]
  radius = 0.25 * np.linalg.norm(target - start_tool)
  extra = {}
  if obstacle:
    extra = dict(
        state_path=lambda t, x, p: [
            ca.sumsqr(arm.positions(x)[-1] - ball) - radius**2],
        state_path_bounds=([0.0], [INF]))

  def end(x, p):
    return ca.vertcat(arm.positions(x)[-1] - target, x[n:])
  zeros = [0.0] * (3 + n)
  return Problem(
      name, 'arms', 2 * n, n, horizon, duration,
      # Controls are torques as a fraction of their limits.
      lambda t, x, u, p: ca.vertcat(
          x[n:], arm.forward_dynamics(x[:n], x[n:], u * limits)),
      [*home, *[0.0] * n],
      running_residuals=lambda t, x, u, p: ca.vertcat(u, 0.1 * x[n:]),
      terminal_constraint=end, terminal_bounds=(zeros, zeros),
      x_bounds=([-2.9] * n + [-3.0] * n, [2.9] * n + [3.0] * n),
      u_bounds=(-1, 1), u_guess=lambda s: hold / limits, compact=True,
      quadrature='left', scheme='euler', **extra, **kwargs)


UR5_HOME = [0.0, -0.6, 1.4, 0.3, 0.2, 0.0]
IIWA_HOME = [0.0, 0.5, 0.0, -1.4, 0.0, 0.8, 0.0]


def arm6():
  return arm_reach('arm6', ur5(), UR5_HOME, seed=100, dev=True)


def arm6_targets():
  return [arm_reach(f'arm6_t{i:02d}', ur5(), UR5_HOME, seed=101 + i)
          for i in range(12)]


def arm7_targets():
  return [arm_reach(f'arm7_t{i:02d}', iiwa(), IIWA_HOME, seed=200 + i)
          for i in range(6)]


def arm7_obstacle():
  return [arm_reach(f'arm7_ball{i}', iiwa(), IIWA_HOME, seed=300 + i,
                    obstacle=True) for i in range(3)]


ALL = [
    pendulum, cartpole, cartpole_weak, acrobot, acrobot_torque, car_obstacles,
    quadrotor2d_obstacles, spheres3d, parking, quadpendulum,
    lambda: quadpendulum(True), arm6, arm6_targets, arm7_targets, arm7_obstacle]
