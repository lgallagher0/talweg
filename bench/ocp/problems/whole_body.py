"""A quadrotor, quadrupeds and a humanoid, with orientations as quaternions.

Every step turns a quaternion by the exponential of a rotation vector, which
keeps its length, so solvers that know nothing of rotations treat it as four
ordinary states. talweg can also take it as a rotation (`manifold=1`), which is
the same problem with steps of size three.

Legged robots use inverse dynamics. Controls are accelerations and contact
forces; joint torques follow from them and are inequalities, and six equalities
say that nothing pushes the base. Forward dynamics of the same robot needs eight
times as much code, and its Jacobian takes ten times as long.

Contacts follow a fixed schedule. Forces act over intervals, and a foot has zero
velocity at both ends of each interval in which it carries force. It is on the
ground at the node where it lands. Its position is not
constrained again after that: together with the velocities that would be nearly
dependent. Forces have a small lower limit because friction cones have no
interior at zero force.
"""

import dataclasses
import functools

import casadi as ca
import numpy as np

import rigid_body as rb
from model import INF, Built, StageKind, Staged, Stages

G = rb.G


def _kind(name, x, u, dynamics, residuals, constraints, k=None):
  k = ca.SX.sym('k') if k is None else k
  return StageKind(name, x.numel(), u.numel(), k, ca.vertcat(x, u),
                   dynamics, ca.vertcat(*residuals), None,
                   ca.vertcat(ca.SX.zeros(0, 1), *constraints))


def _yaw(angle):
  return np.array([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)])


# Quadrotor. x = [position, quaternion, velocity, body rates], u = four thrusts
# as a fraction of what hovering takes.


class Quadrotor:
  mass, arm, drag = 0.8, 0.17, 0.016  # Drag torque per unit of thrust.
  inertia = np.array([0.006, 0.006, 0.011])
  dt = 0.04
  max_thrust = 2.2
  radius = 0.25  # Kept clear of obstacles.

  def __init__(self, spheres, goal, max_rate=12.0):
    self.spheres, self.max_rate = spheres, max_rate
    self.goal = np.asarray(goal, float)
    self.weights = dict(position=0.3, angle=0.3, velocity=0.2, rate=0.1)

  def ode(self, x, u):
    thrust = u * self.mass * G / 4
    w, inertia = x[10:13], ca.DM(self.inertia)
    torque = ca.vertcat(
        self.arm * (thrust[1] - thrust[3]), self.arm * (thrust[2] - thrust[0]),
        self.drag * (thrust[0] - thrust[1] + thrust[2] - thrust[3]))
    acc = rb.rotation(x[3:7]) @ ca.vertcat(0, 0, ca.sum1(thrust) / self.mass)
    return ca.vertcat(x[7:10], w, acc - ca.DM([0, 0, G]),
                      (torque - ca.cross(w, inertia * w)) / inertia)

  @staticmethod
  def move(x, step):
    return ca.vertcat(x[:3] + step[:3],
                      rb.quat_product(x[3:7], rb.quat_exp(step[3:6])),
                      x[7:] + step[6:])

  def errors(self, x):
    w = self.weights
    return ca.vertcat(
        w['position'] * (x[:3] - self.goal[:3]),
        w['angle'] * rb.rotation_error(x[3:7], self.goal[3:7]),
        w['velocity'] * x[7:10], w['rate'] * x[10:13])

  def clear(self, x):
    return [ca.sumsqr(x[:3] - ca.DM(c)) - (r + self.radius)**2
            for c, r in self.spheres]

  def kinds(self, exact_end):
    x, u = ca.SX.sym('x', 13), ca.SX.sym('u', 4)
    middle = self.move(x, self.dt / 2 * self.ode(x, u))
    after = self.move(x, self.dt * self.ode(middle, u))
    run = _kind('run', x, u, after,
                [np.sqrt(self.dt) * ca.vertcat(self.errors(x), u - 1)],
                self.clear(x))
    end = [x[:3] - self.goal[:3], rb.rotation_error(x[3:7], self.goal[3:7]),
           x[7:]]
    term = _kind('term', x, ca.SX.sym('u', 0), None,
                 [] if exact_end else [5 * self.errors(x)],
                 self.clear(x) + (end if exact_end else []))
    return [run, term]

  def stages(self, x0, horizon, exact_end):
    out, count = Stages(), len(self.spheres)
    limits = np.array([INF] * 10 + [self.max_rate] * 3)
    x0 = np.asarray(x0, float)
    for k in range(horizon + 1):
      s = k / horizon
      # Straight ahead and level, turning at an even rate.
      guess = (1 - s) * x0 + s * self.goal
      guess[3:7] /= max(np.linalg.norm(guess[3:7]), 1e-3)
      last = k == horizon
      rows = 12 if last and exact_end else 0
      lower = [0.0 if k else -INF] * count + [0.0] * rows
      out.add(int(last), x_lower=-limits, x_upper=limits, u_lower=0.0,
              u_upper=self.max_thrust, c_lower=lower,
              c_upper=[INF] * count + [0.0] * rows, x_guess=guess, u_guess=1.0)
    return out

  def built(self, starts, horizon, exact_end=True):
    kinds = self.kinds(exact_end)
    x, u = ca.SX.sym('x', 13), ca.SX.sym('u', 4)
    rate = self.ode(x, u)
    turn = rb.quat_product(x[3:7], ca.vertcat(rate[3:6] / 2, 0))
    ode = ca.Function('ode', [x, u], [
        ca.vertcat(rate[:3], turn, rate[6:])])
    return Built(kinds, [self.stages(x0, horizon, exact_end).data(kinds, x0)
                         for x0 in starts], [ode, None], self.dt)


REST = [0.0] * 6


# Centres and radii.
SPHERES = [((1.2, 0.25, 0.1), 0.5), ((1.4, -1.0, 0.3), 0.5),
           ((2.6, 0.7, -0.4), 0.55), ((2.7, -0.5, 0.5), 0.5),
           ((3.8, -0.1, -0.1), 0.45), ((3.9, 0.9, 0.5), 0.4)]


def quadrotor3d_obstacles():
  """Through three rows of spheres to a point behind them, turned by 120
  degrees."""
  start = [0, 0, 0, *_yaw(0), *REST]
  goal = [5, 0.2, 0.3, *_yaw(2 * np.pi / 3), *REST]
  return Staged(
      'quadrotor3d_obstacles', 'quadrotor',
      lambda: Quadrotor(SPHERES, goal).built([start], 60), quaternions=[3])


def quadrotor3d_recover():
  """Starts upside down and falling, and must end level and at rest."""
  half = np.deg2rad(170) / 2
  start = [0, 0, 0, np.sin(half), 0, 0, np.cos(half), 0.5, 0, -1.0, 0.5, 0.3, 0]
  goal = [0, 0, 0, *_yaw(0), *REST]
  return Staged(
      'quadrotor3d_recover', 'quadrotor',
      lambda: Quadrotor([], goal, 15.0).built([start], 50), quaternions=[3])


# Legged robots. x = [q, v], u = [accelerations / ACC, forces / weight per foot].

ACC = 10.0


@dataclasses.dataclass
class Foot:
  """A point contact, or a flat sole if it has a size."""
  frame: str
  half_length: float = 0.0
  half_width: float = 0.0

  @property
  def flat(self):
    return self.half_length > 0

  @property
  def size(self):  # Of its force, and of its velocity.
    return 6 if self.flat else 3


class Legged:
  friction = 0.7
  min_force, max_force = 0.02, 4.0  # Vertical, as a fraction of the weight.
  torque_share = 0.9  # Of the rated torques.

  def __init__(self, robot, feet, posture, dt, limits=1.0):
    """`posture` holds joint angles for standing upright."""
    self.robot, self.feet, self.dt = robot, feet, dt
    self.nq, self.nv, self.nx = robot.nq, robot.nv, robot.nq + robot.nv
    self.posture = np.asarray(posture, float)
    self.torque = self.torque_share * limits * np.array(
        [b.effort for b in robot.joints])
    self.weight = robot.mass * G
    q = ca.SX.sym('q', self.nq)
    points = robot.frame_positions(q)
    self.foot_points = ca.Function('feet', [q], [
        ca.horzcat(*(points[f.frame] for f in feet))])
    # The ground is where the feet are when standing.
    level = np.concatenate([[0, 0, 0], _yaw(0), self.posture])
    self.height = -float(np.mean(np.asarray(self.foot_points(level))[2]))
    self.stand = np.concatenate([[0, 0, self.height], _yaw(0), self.posture])
    self.standing_feet = np.asarray(self.foot_points(self.stand))

  def split_forces(self, u, stance):
    """Forces of the feet on the ground, in newtons, and their scaled values."""
    scaled, real, at = {}, {}, self.nv
    for i in stance:
      foot = self.feet[i]
      part = scaled[i] = u[at:at + foot.size]
      force = self.weight * part[:3]
      # Moments in units of the weight on the edge of the sole.
      real[i] = (force, self.weight * foot.half_length * part[3:6]
                 if foot.flat else None)
      at += foot.size
    return real, scaled

  def dynamics_gap(self, x, u, stance):
    real, _ = self.split_forces(u, stance)
    return self.robot.inverse_dynamics(
        x[:self.nq], x[self.nq:], ACC * u[:self.nv],
        {self.feet[i].frame: f for i, f in real.items()})

  def force_rows(self, x, u, stance):
    """Positive when no foot slips or tips over."""
    rows = []
    _, scaled = self.split_forces(u, stance)
    for i, f in scaled.items():
      foot = self.feet[i]
      rows.append(self.friction**2 * f[2]**2 - f[0]**2 - f[1]**2)
      if foot.flat:
        # Moments in the axes of the sole, whose z axis is the world's.
        m = self.robot.frame_axes(x[:self.nq], foot.frame).T @ f[3:6]
        width = foot.half_width / foot.half_length
        rows += [f[2] - m[1], f[2] + m[1], width * f[2] - m[0],
                 width * f[2] + m[0], self.friction * width * f[2] - m[2],
                 self.friction * width * f[2] + m[2]]
    return rows

  def foot_rows(self, x, stance):
    """Velocities of planted feet, then the height of all feet. For soles also
    their tilt and where they are."""
    moving = self.robot.frame_velocities(x[:self.nq], x[self.nq:])
    points = self.robot.frame_positions(x[:self.nq])
    planted = []
    for i in stance:
      linear, angular = moving[self.feet[i].frame]
      planted += [linear, angular] if self.feet[i].flat else [linear]
    poses = []
    for foot in self.feet:
      poses.append(points[foot.frame][2])
      if foot.flat:
        poses.append(self.robot.frame_axes(x[:self.nq], foot.frame)[2, :2].T)
        poses.append(points[foot.frame][:2])
    return planted, poses

  def kind(self, name, stance, planted_feet, residuals, last=False, end=None,
           k=None):
    """Feet in `stance` carry force, and `planted_feet` do not move.
    `residuals(x)` is a list of state costs, which may use the stage number k;
    `end(x)` rows for the end."""
    x = ca.SX.sym('x', self.nx)
    size = 0 if last else self.nv + sum(self.feet[i].size for i in stance)
    u = ca.SX.sym('u', size)
    planted, poses = self.foot_rows(x, planted_feet)
    if last:
      return _kind(name, x, u, None, residuals(x),
                   (planted if end is None else [end(x)]) + poses, k)
    v, acc = x[self.nq:], ACC * u[:self.nv]
    after = ca.vertcat(
        self.robot.integrate(x[:self.nq],
                             self.dt * v + self.dt**2 / 2 * acc),
        v + self.dt * acc)
    tau = self.dynamics_gap(x, u, stance)
    # Forces, and moments over the length of a leg.
    base = ca.vertcat(tau[:3], tau[3:6] / self.height) / self.weight
    share = np.zeros(size)
    at = self.nv
    for i in stance:
      share[at + 2], at = 1 / len(stance), at + self.feet[i].size
    effort = ca.vertcat(0.03 * u[:self.nv], 0.3 * (u - share)[self.nv:])
    return _kind(
        name, x, u, after,
        [np.sqrt(self.dt) * r for r in [*residuals(x), effort]],
        [base, tau[6:] / self.torque, *self.force_rows(x, u, stance),
         *planted, *poses], k)

  def ode(self, stance):
    """The real motion while accelerations of joints and contact forces are
    held: the base then follows from the six equations a solver may only satisfy
    at the nodes."""
    nu = self.nv + sum(self.feet[i].size for i in stance)
    x, u = ca.SX.sym('x', self.nx), ca.SX.sym('u', nu)
    free = ca.vertcat(ca.SX.zeros(6), u[6:])
    gap = self.dynamics_gap(x, free, stance)[:6]
    mass = ca.jacobian(self.dynamics_gap(x, u, stance)[:6], u[:6]) / ACC
    parts = ca.Function('parts', [x, u], [mass, -gap])
    xm, um = ca.MX.sym('x', self.nx), ca.MX.sym('u', nu)
    base = ca.solve(*parts(xm, um), 'ldl')
    v, quat = xm[self.nq:], xm[3:7]
    return ca.Function('ode', [xm, um], [ca.vertcat(
        rb.rotation(quat) @ v[:3],
        rb.quat_product(quat, ca.vertcat(v[3:6] / 2, 0)), v[6:], base,
        ACC * um[6:self.nv])])

  def stages(self, plan, x0, horizon, guess, end_rows=0, clearance=0.05,
             landing=None, window=None, finish=None, settle=0):
    """`plan` lists (stance, planted feet, kind) for every stage; the last kind
    is the end. A foot that is not planted at one node but is at the next lands
    there. `landing`
    maps soles to the point where they must land.

    For a controller, `window` takes stages first..last out of a longer plan,
    `finish` maps the last one to what an entry of the plan has, and feet need
    no clearance during the first `settle` stages."""
    out, joints = Stages(), self.robot.joints
    x_lower = np.concatenate([[-INF] * 7, [b.lower for b in joints],
                              [-INF] * 6, [-b.speed for b in joints]])
    x_upper = np.concatenate([[INF] * 7, [b.upper for b in joints],
                              [INF] * 6, [b.speed for b in joints]])
    first, end = window or (0, len(plan) - 1)
    for k in range(end - first + 1):
      stance, planted, kind = plan[first + k]
      last = k == end - first
      if last and finish:
        stance, planted, kind = finish(stance, planted)
      lower, upper, u_lower, u_upper, u_guess = [], [], [], [], []
      if not last:
        lower += [0.0] * 6 + [-1.0] * self.robot.nj
        upper += [0.0] * 6 + [1.0] * self.robot.nj
        u_lower, u_upper = [-INF] * self.nv, [INF] * self.nv
        u_guess = [0.0] * self.nv
        for i in stance:
          rows, extra = (7, 3) if self.feet[i].flat else (1, 0)
          lower, upper = lower + [0.0] * rows, upper + [INF] * rows
          u_lower += [-INF, -INF, self.min_force] + [-INF] * extra
          u_upper += [INF, INF, self.max_force] + [INF] * extra
          u_guess += [0.0, 0.0, 1 / len(stance)] + [0.0] * extra
      if last and end_rows:
        lower, upper = lower + [0.0] * end_rows, upper + [0.0] * end_rows
      else:
        rows = sum(self.feet[i].size for i in planted)
        # The first state is given, so its rows say nothing.
        lower += [0.0 if k else -INF] * rows
        upper += [0.0 if k else INF] * rows
      for i, foot in enumerate(self.feet):
        extra = 4 if foot.flat else 0
        if i not in planted:
          height = self._swing_height(plan, first + k, i, clearance)
          lower += [height if k >= settle else -INF] + [-INF] * extra
          upper += [INF] * (1 + extra)
        elif k and i not in plan[first + k - 1][1]:
          at = [0.0] * 3 + list(landing[i]) if foot.flat else [0.0]
          lower, upper = lower + at, upper + at
        else:
          lower, upper = lower + [-INF] * (1 + extra), upper + [INF] * (1 + extra)
      out.add(kind, x_lower=x_lower, x_upper=x_upper, u_lower=u_lower,
              u_upper=u_upper, c_lower=lower, c_upper=upper,
              x_guess=guess(k / horizon), u_guess=u_guess)
    return out

  def _swing_height(self, plan, k, foot, clearance):
    up = down = k
    while up and foot not in plan[up - 1][1]:
      up -= 1
    while down < len(plan) and foot not in plan[down][1]:
      down += 1
    if k == 0 or down == len(plan):
      return -INF
    return clearance * np.sin(np.pi * (k - up + 1) / (down - up + 1))**2

  def place(self, base, turn, feet, joints=None):
    """Joint angles that put the feet at given points, with a given base pose."""
    q = ca.SX.sym('q', self.nq)
    miss = self.foot_points(q) - ca.DM(feet)
    f = ca.Function('miss', [q], [ca.vec(miss), ca.jacobian(ca.vec(miss), q[7:])])
    at = np.concatenate([base, turn, self.posture if joints is None else joints])
    for _ in range(100):
      r, jac = (np.asarray(a) for a in f(at))
      at[7:] -= np.linalg.lstsq(jac, r.ravel(), rcond=1e-9)[0]
    assert np.abs(r).max() < 1e-10, 'feet out of reach'
    return at

  def pose_cost(self, target, base=1.0, angle=1.0, joints=0.3, speed=0.1):
    """Distance to a state, for `kind`."""
    def cost(x):
      q, v = x[:self.nq], x[self.nq:]
      return [base * (q[:3] - target[:3]),
              angle * rb.rotation_error(q[3:7], target[3:7]),
              joints * (q[7:] - target[7:self.nq]), speed * v[:6],
              0.3 * speed * v[6:]]
    return cost

  def keep_planted(self, x, v, stance):
    """The closest velocities to v that keep feet from moving."""
    sym = ca.SX.sym('v', self.nv)
    planted, _ = self.foot_rows(ca.vertcat(ca.DM(x), sym), stance)
    jac = np.asarray(ca.DM(ca.evalf(ca.jacobian(ca.vertcat(*planted), sym))))
    return v - np.linalg.pinv(jac) @ (jac @ v)

  def at_rest(self, x):
    return x[self.nq:]


def _schedule(phases):
  """[(stance, steps), ...] to (stance, planted feet) per node, with one more at
  the end."""
  stances = [stance for stance, steps in phases for _ in range(steps)]
  stances.append(stances[-1])
  return [(now, tuple(sorted({*before, *now})))
          for before, now in zip([stances[0], *stances], stances)]


@functools.lru_cache(None)
def go2():
  # Hip, thigh and calf of each leg. Rated torques are 24, 24 and 45 Nm.
  return Legged(rb.go2(), [Foot(f) for f in (
      'FL_foot', 'FR_foot', 'RL_foot', 'RR_foot')], [0.0, 0.8, -1.5] * 4, 0.02)


@functools.lru_cache(None)
def anymal():
  return Legged(rb.anymal(), [Foot(f) for f in (
      'LF_FOOT', 'RF_FOOT', 'LH_FOOT', 'RH_FOOT')],
                [0.0, 0.7, -1.0, 0.0, -0.7, 1.0] * 2, 0.025)


ALL_FEET, PAIR_A, PAIR_B = (0, 1, 2, 3), (0, 3), (1, 2)


def build_legged(legged, phases, x0, target, end_pose=False, cost=None,
                 clearance=0.05, landing=None, end_rows=None, more=None,
                 guesses=None, timed=None):
  """One kind per set of feet that push and are planted. Ends at rest, close to
  `target` or, with `end_pose`, with the base exactly there. `end_rows(x)` gives
  more equalities for the end, `more` positive constraints for every node, as in
  StageKind. `guesses` are functions of s in [0, 1] to states, one per
  instance. `timed(k)` gives a cost that depends on the stage number."""
  schedule = _schedule(phases)
  sets = list(dict.fromkeys(schedule))
  number = ca.SX.sym('k')
  cost = timed(number) if timed else cost or legged.pose_cost(target)
  digits = lambda feet: ''.join(map(str, feet))
  kinds = [legged.kind(f'push{digits(a)}_hold{digits(b)}', a, b, cost,
                       k=number)
           for a, b in sets]

  def end(x):
    rows = [legged.at_rest(x)]
    if end_pose:
      rows += [x[:3] - target[:3], rb.rotation_error(x[3:7], target[3:7])]
    if end_rows:
      rows.append(end_rows(x))
    return ca.vertcat(*rows)

  def end_cost(x):
    if timed:
      return cost(x)
    return [5 * r for r in legged.pose_cost(target)(x)[:3]]
  kinds.append(legged.kind('term', *schedule[-1], end_cost, True, end,
                           number))
  plan = [(*s, sets.index(s)) for s in schedule[:-1]] + [
      (*schedule[-1], len(sets))]

  def guess(s):
    x = np.concatenate([(1 - s) * x0[:legged.nq] + s * target[:legged.nq],
                        np.zeros(legged.nv)])
    x[3:7] /= np.linalg.norm(x[3:7])
    return x
  num_end = end(ca.SX.sym('x', legged.nx)).numel()
  if more:
    kinds = [dataclasses.replace(kind, more=more) for kind in kinds]
  instances = []
  for start in guesses or [guess]:
    stages = legged.stages(plan, x0, len(plan) - 1, start, num_end, clearance,
                           landing)
    if more:
      bounds = stages.values
      for k in range(len(plan)):
        # The first state is given, so its rows say nothing.
        bounds['c_lower'][k] += [0.0 if k else -INF] * more.size
        bounds['c_upper'][k] += [INF] * more.size
    instances.append(stages.data(kinds, x0))
  return Built(kinds, instances,
               [legged.ode(a) for a, _ in sets] + [None], legged.dt)


def _quadruped(name, make, **kwargs):
  return Staged(name, 'quadruped', make, quaternions=[3], source=(
      'Unitree Go2 (MPL-2.0)' if name.startswith('go2') else
      'ANYmal B (BSD-3-Clause)') + ', example-robot-data', **kwargs)


def _stand_up(legged, crouch):
  def build():
    robot = legged()
    low = robot.place([-0.02, 0, crouch * robot.height], _yaw(0),
                      robot.standing_feet)
    # Upright, with the weight moved to one side and the body turned.
    high = robot.place([0.02, 0.03, robot.height], _yaw(0.15),
                       robot.standing_feet)
    rest = np.zeros(robot.nv)
    return build_legged(robot, [(ALL_FEET, 40)], np.concatenate([low, rest]),
                         np.concatenate([high, rest]), end_pose=True)
  return build


def _trot(legged, distance, swing):
  def build():
    robot = legged()
    rest, target = np.zeros(robot.nv), robot.stand.copy()
    target[0] += distance
    target[3:7] = _yaw(0.2)
    phases = [(ALL_FEET, 6)]
    for pair in (PAIR_A, PAIR_B, PAIR_A, PAIR_B):
      phases += [(pair, swing), (ALL_FEET, 3)]
    phases.append((ALL_FEET, 6))
    return build_legged(
        robot, phases, np.concatenate([robot.stand, rest]),
        np.concatenate([target, rest]))
  return build


def _jump(legged, distance, flight):
  def build():
    robot = legged()
    rest, target = np.zeros(robot.nv), robot.stand.copy()
    target[0] += distance
    target[3:7] = _yaw(0.3)
    return build_legged(
        robot, [(ALL_FEET, 18), ((), flight), (ALL_FEET, 18)],
        np.concatenate([robot.stand, rest]), np.concatenate([target, rest]))
  return build


# Humanoid.


@functools.lru_cache(None)
def g1():
  """The Unitree G1 with its six wrist joints locked: 23 joints. Soles are
  rectangles below the ankles."""
  robot = rb.g1()
  feet = []
  for side in ('left', 'right'):
    robot.add_frame(f'{side}_sole', f'{side}_ankle_roll_link',
                    (0.035, 0.0, -0.035))
    feet.append(Foot(f'{side}_sole', 0.08, 0.025))
  bent = {'hip_pitch': -0.3, 'knee': 0.6, 'ankle_pitch': -0.3,
          'shoulder_pitch': 0.3, 'elbow': 0.9}
  posture = [next((angle for key, angle in bent.items() if key in b.name), 0.0)
             for b in robot.joints]
  for i, b in enumerate(robot.joints):
    if 'shoulder_roll' in b.name:
      posture[i] = 0.2 if 'left' in b.name else -0.2
  return Legged(robot, feet, posture, 0.025)


def _humanoid(name, make, **kwargs):
  return Staged(name, 'humanoid', make, quaternions=[3], source=(
      'Unitree G1 (BSD-3-Clause), example-robot-data'), **kwargs)


def g1_balance():
  """Pushed while standing: takes the speed out and stands upright again."""
  def build():
    robot = g1()
    push = np.zeros(robot.nv)
    # Turning about the ankles, so that the soles stay planted.
    speed, lever = 0.35, robot.height
    push[0], push[4] = speed, speed / lever
    for i, b in enumerate(robot.robot.joints):
      if 'ankle_pitch' in b.name:
        push[6 + i] = -speed / lever
    push = robot.keep_planted(robot.stand, push, (0, 1))
    return build_legged(
        robot, [((0, 1), 40)], np.concatenate([robot.stand, push]),
        np.concatenate([robot.stand, 0 * push]), end_pose=True)
  return _humanoid('g1_balance', build)


def g1_step():
  """Shifts its weight, and puts the left foot down 25 cm ahead."""
  def build():
    robot = g1()
    rest, target = np.zeros(robot.nv), robot.stand.copy()
    target[0] += 0.12
    return build_legged(
        robot, [((0, 1), 16), ((1,), 20), ((0, 1), 16)],
        np.concatenate([robot.stand, rest]), np.concatenate([target, rest]),
        landing={0: robot.standing_feet[:2, 0] + [0.25, 0.0]})
  return _humanoid('g1_step', build)


ALL = [
    quadrotor3d_obstacles, quadrotor3d_recover,
    lambda: _quadruped('go2_stand', _stand_up(go2, 0.6)),
    lambda: _quadruped('go2_trot', _trot(go2, 0.35, 11)),
    lambda: _quadruped('go2_jump', _jump(go2, 0.25, 14)),
    lambda: _quadruped('anymal_stand', _stand_up(anymal, 0.7)),
    lambda: _quadruped('anymal_trot', _trot(anymal, 0.4, 12)),
    lambda: _quadruped('anymal_jump', _jump(anymal, 0.25, 11)),
    g1_balance, g1_step,
]
