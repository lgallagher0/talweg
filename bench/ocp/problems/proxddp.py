"""The kinds of problem that Aligator's authors benchmark ProxDDP on.

Written from the descriptions in github.com/Simple-Robotics/aligator-bench
(commit d2ef4e8), which has no licence: nothing is copied from it, and random
instances are our own draws from the same distributions. Robots come from
example-robot-data, through rigid_body.py.

  ur5_reach      A hand position at the end; no limits.
  ur5_slalom     The same around a pillar, through a point half way.
  ur10_throw     Carries a ball, lets go after 0.8 s, and the ball has to be at
                 a point 1.2 s later. Torque limits.
  solo_yoga      A quadruped tilts its trunk and lifts one front foot, then the
                 opposite pair, then puts one back. 400 steps.
  solo_stand     Rears up on its hind legs. 400 steps.

Costs, steps, horizons and the semi-implicit Euler grid are theirs. Differences:

- **Contacts are lifted.** Theirs eliminates contact forces by solving a small
  linear system inside the dynamics, regularized by 1e-10 (1e-6 for the ball).
  Here forces are controls, and the equations that define them are equality
  constraints. For Solo-12 the accelerations are controls as well, and torques
  follow from them. The solutions are the same, as the constraints have full
  rank, but stages have 18 to 30 controls instead of 12, and equalities.
- **The base of Solo-12** has the same coordinates as theirs: a position and
  yaw, pitch and roll, with their rates as velocities.
- **The ball** weighs 0.2 kg, starts in the hand, and its contact holds it
  there. Theirs is a mug of 1 g at an offset.
- **Solo-12's friction cost** when standing up is on f_x^2 + f_y^2 - (mu f_z)^2
  and -f_z in units of newtons, as theirs, with mu = 0.01.
- **Guesses** are theirs: the initial state everywhere and zero controls, but
  the targets of the cost for `solo_stand`. Lifted forces start at what holds
  the ball, or the robot at rest.
- **Starts of `ur5_slalom`** are drawn again until they clear the pillar by 5%,
  and the given first node has no rows for it.
- **Left out:** Bolt, which has no constraints, and Panda, another arm.
- **Targets of `ur10_throw`** are drawn with a deviation of 5 m, as theirs, so
  some may be out of reach.
- **Tolerances** are ours, 1e-6. Theirs are 1e-5 for `ur5_reach` and
  `ur10_throw`, 1e-4 for `ur5_slalom`, and 1e-3 for Solo-12.
"""

import casadi as ca
import numpy as np

import rigid_body as rb
from model import INF, Built, StageKind, Staged, Stages

SOURCE = 'after aligator-bench; example-robot-data'
DT = 0.01


def _kind(name, x, u, dynamics, residuals, constraints=(), k=None):
  return StageKind(name, x.numel(), u.numel(), ca.SX.sym('k') if k is None else k,
                   ca.vertcat(x, u), dynamics, ca.vertcat(*residuals), None,
                   ca.vertcat(ca.SX.zeros(0, 1), *constraints))


def _solve(a, b):
  """a^-1 b for a positive definite matrix, by L D L' written out."""
  n = a.shape[0]
  low, d, y, x = {}, [], [], [None] * n
  for i in range(n):
    for j in range(i):
      low[i, j] = (a[i, j] - sum(
          low[i, k] * low[j, k] * d[k] for k in range(j))) / d[j]
    d.append(a[i, i] - sum(low[i, k]**2 * d[k] for k in range(i)))
    y.append(b[i] - sum(low[i, k] * y[k] for k in range(i)))
  for i in reversed(range(n)):
    x[i] = y[i] / d[i] - sum(low[k, i] * x[k] for k in range(i + 1, n))
  return ca.vertcat(*x)


# Arms. Their base is fixed: position 0, quaternion (0, 0, 0, 1).


class Arm:

  def __init__(self, robot):
    self.robot, self.n = robot, robot.nj
    self.effort = np.array([b.effort for b in robot.joints])
    self.speed = np.array([b.speed for b in robot.joints])

  def _full(self, q):
    return ca.vertcat(ca.DM([0, 0, 0, 0, 0, 0, 1]), q)

  def torques(self, q, v, a):
    still = ca.DM.zeros(6)
    return self.robot.inverse_dynamics(
        self._full(q), ca.vertcat(still, v), ca.vertcat(still, a))[6:]

  def acceleration(self, q, v, tau):
    a = ca.SX.sym('a', self.n)
    full = self.torques(q, v, a)
    mass = ca.jacobian(full, a)
    return _solve(mass, tau - ca.substitute(full, a, ca.SX.zeros(self.n)))

  def points(self, q):
    return self.robot.frame_positions(self._full(q))

  def hold(self, q):
    """Torques at rest."""
    q = np.asarray(q, float)
    zero = ca.DM.zeros(self.n)
    return np.asarray(ca.DM(self.torques(ca.DM(q), zero, zero))).ravel()

  def point(self, q, name='tool0'):
    s = ca.SX.sym('q', self.n)
    f = ca.Function('f', [s], [self.points(s)[name]])
    return np.asarray(f(np.asarray(q, float))).ravel()


def _semi_implicit(q, v, acc):
  after = v + DT * acc
  return ca.vertcat(q + DT * after, after)


def _arm_symbols(arm):
  x, u = ca.SX.sym('x', 2 * arm.n), ca.SX.sym('u', arm.n)
  acc = arm.acceleration(x[:arm.n], x[arm.n:], u)
  ode = ca.Function('ode', [x, u], [ca.vertcat(x[arm.n:], acc)])
  return x, u, _semi_implicit(x[:arm.n], x[arm.n:], acc), ode


def ur5_reach(count=16):
  def build():
    arm = Arm(rb.ur5())
    n = arm.n
    x, u, after, ode = _arm_symbols(arm)
    xe = ca.SX.sym('x', 2 * n)
    kinds = [
        _kind('run', x, u, after,
              [np.sqrt(DT * 1e-4) * x, np.sqrt(DT * 1e-3) * u]),
        _kind('term', xe, ca.SX.sym('u', 0), None, [1e-4 * xe],
              [arm.points(xe[:n])['tool0']])]
    rng, instances = np.random.default_rng(42), []
    for _ in range(count):
      # Anywhere in a cone above the arm, within nine tenths of its reach.
      reach = rng.uniform(0.2, 0.9 * 0.8394)
      around = rng.uniform(0, 2 * np.pi)
      down = np.deg2rad(rng.uniform(20, 85))
      target = reach * np.array([np.sin(down) * np.cos(around),
                                 np.sin(down) * np.sin(around), np.cos(down)])
      x0 = np.concatenate([rng.standard_normal(n), np.zeros(n)])
      stages = Stages()
      for _ in range(100):
        stages.add(0, x_guess=x0, u_guess=0.0, c_lower=[], c_upper=[])
      stages.add(1, x_guess=x0, u_guess=[], c_lower=target, c_upper=target)
      instances.append(stages.data(kinds, x0))
    return Built(kinds, instances, [ode, None], DT)
  return Staged('ur5_reach', 'proxddp', build, num_instances=count,
                source=SOURCE)


SLALOM_LINKS = ('ee_link', 'forearm_link', 'wrist_1_link', 'upper_arm_link')


def ur5_slalom(instance):
  """The cost pulls towards the start, so each instance has its own functions."""
  pillar, clearance = np.array([0.5, -0.3]), 0.09 + 0.1
  steps, middle, point = 240, 120, [0.8, 0.1, 0.4]

  def build():
    arm = Arm(rb.ur5(('tool0', *SLALOM_LINKS)))
    n = arm.n
    x, u, after, ode = _arm_symbols(arm)
    places = arm.points(x[:n])
    clear = [ca.sumsqr(places[name][:2] - ca.DM(pillar))
             for name in SLALOM_LINKS]
    is_clear = ca.Function('clear', [x], [ca.mmin(ca.vertcat(*clear))])
    rng, found = np.random.default_rng(1515), -1
    while found < instance:
      end = np.array([0.0, -0.4, 0.3]) + 0.05 * rng.standard_normal(3)
      x0 = np.concatenate([rng.standard_normal(n), np.zeros(n)])
      found += float(is_clear(x0)) > 1.05 * clearance**2
    weights = np.sqrt(DT * np.repeat([1e-2, 1e-1], n))
    cost = [weights * (x - x0), np.sqrt(DT * 1e-3) * u]
    tool = [places['tool0']]
    kinds = [_kind('run', x, u, after, cost, clear),
             _kind('middle', x, u, after, cost, clear + tool),
             _kind('term', x, ca.SX.sym('u', 0), None, [1e-2 * (x - x0)], tool)]
    stages = Stages()
    for k in range(steps):
      # The first node is given.
      low, at = [clearance**2 if k else -INF] * 4, point * (k == middle)
      stages.add(int(k == middle), x_guess=x0, u_guess=0.0, c_lower=low + at,
                 c_upper=[INF] * 4 + at)
    stages.add(2, x_guess=x0, u_guess=[], c_lower=end, c_upper=end)
    return Built(kinds, [stages.data(kinds, x0)], [ode, ode, None], DT)
  return Staged(f'ur5_slalom_{instance}', 'proxddp', build, source=SOURCE)


def ur10_throw(count=16):
  mass, kp = 0.2, 1e-3

  def build():
    arm = Arm(rb.ur10())
    n = arm.n
    x, tau, force = (ca.SX.sym(*a) for a in (
        ('x', 2 * n + 6), ('u', n), ('f', 3)))
    q, ball, v, speed = x[:n], x[n:n + 3], x[n + 3:2 * n + 3], x[2 * n + 3:]
    tool = arm.points(q)['tool0']
    slope = ca.jacobian(tool, q)
    gravity = ca.DM([0, 0, -rb.G])

    def motion(push, u):
      """Of the arm and the ball, if it pushes the ball with a force."""
      acc = arm.acceleration(q, v, tau - slope.T @ push)
      fall = push / mass + gravity
      after = v + DT * acc, speed + DT * fall
      return acc, fall, ca.vertcat(q + DT * after[0], ball + DT * after[1],
                                   *after), ca.Function('ode', [x, u], [
                                       ca.vertcat(v, speed, acc, fall)])
    held, free = ca.vertcat(tau, force), tau
    acc, fall, after, ode = motion(force, held)
    moving = slope @ v
    # The hand accelerates like the ball, but for what closes a gap.
    grip = (slope @ acc + ca.jtimes(moving, q, v) - fall
            + 2 * np.sqrt(kp) * (moving - speed) + kp * (tool - ball))
    _, _, flying, ode_free = motion(ca.SX.zeros(3), free)

    q0 = np.zeros(n)  # Stretched out: the package has no other posture.
    start = arm.point(q0)
    weight = np.array([0, 0, mass * rb.G])
    pull = np.asarray(ca.Function('j', [x], [slope])(
        np.concatenate([q0, np.zeros(n + 6)])))
    rest = arm.hold(q0) + pull.T @ weight
    w = np.sqrt(DT * np.array([1e-3] * n + [0.0] * 3 + [0.1] * n + [0.0] * 3))
    home = np.concatenate([q0, start, np.zeros(n + 3)])
    keep = np.flatnonzero(w)
    cost = [ca.vertcat(*(w[i] * (x[int(i)] - home[i]) for i in keep)),
            np.sqrt(DT * 1e-5) * (tau - rest)]
    last = np.sqrt(np.array([1e-4] * n + [1e-6] * (n + 6)))
    kinds = [
        _kind('held', x, held, after, cost, [grip]),
        _kind('free', x, free, flying, cost),
        _kind('term', x, ca.SX.sym('u', 0), None, [last * (x - home)], [ball])]
    speeds = np.full(2 * n + 6, INF)
    speeds[n + 3:2 * n + 3] = arm.speed
    speeds[n + 3 + 2] = INF  # Theirs leaves out the elbow.
    rng, instances = np.random.default_rng(1515), []
    for _ in range(count):
      target = np.array([2.4, 0.0, 0.5]) + 5 * rng.standard_normal(3)
      stages = Stages()
      for k in range(200):
        if k <= 80:
          limit = np.concatenate([arm.effort, [INF] * 3])
          stages.add(0, x_guess=home, u_guess=np.concatenate([np.zeros(n), weight]),
                     u_lower=-limit, u_upper=limit, c_lower=[0.0] * 3,
                     c_upper=[0.0] * 3)
        else:
          stages.add(1, x_guess=home, u_guess=0.0, u_lower=-arm.effort,
                     u_upper=arm.effort, c_lower=[], c_upper=[])
      stages.add(2, x_guess=home, u_guess=[], x_lower=-speeds, x_upper=speeds,
                 c_lower=target, c_upper=target)
      instances.append(stages.data(kinds, home))
    return Built(kinds, instances, [ode, ode_free, None], DT)
  return Staged('ur10_throw', 'proxddp', build, num_instances=count,
                source=SOURCE)


# Solo-12. q = [position, yaw, pitch, roll, joints], v = its rates,
# u = [accelerations / ACC, forces / weight for each foot on the ground].

FEET = ('FL_FOOT', 'FR_FOOT', 'HL_FOOT', 'HR_FOOT')
ACC = 10.0
# Of the package: abduction, hip and knee of each leg, in the order of joints.
STANDING = {'FL': (0.1, 0.8, -1.6), 'FR': (-0.1, 0.8, -1.6),
            'HL': (0.1, -0.8, 1.6), 'HR': (-0.1, -0.8, 1.6)}


class Solo:

  def __init__(self):
    self.robot = rb.solo12()
    self.nv = 6 + self.robot.nj
    self.weight = self.robot.mass * rb.G
    names = [b.name for b in self.robot.joints]
    self.posture = [STANDING[name[:2]][('HAA', 'HFE', 'KFE').index(name[3:])]
                    for name in names]
    q = ca.SX.sym('q', self.nv)
    self.feet = ca.Function('feet', [q], [
        ca.horzcat(*(self.points(q)[f] for f in FEET))])
    # The feet hang 1 cm above the ground, and are held there.
    low = self.feet(self.home(0.0))[2, 1]
    self.stand = self.home(0.01 - float(low))
    self.effort = np.array([b.effort for b in self.robot.joints])

  def home(self, height):
    return np.array([0, 0, height, 0, 0, 0, *self.posture])

  @staticmethod
  def turn(q):
    """The quaternion of the base."""
    axes = [ca.vertcat(0, 0, ca.sin(q[3] / 2), ca.cos(q[3] / 2)),
            ca.vertcat(0, ca.sin(q[4] / 2), 0, ca.cos(q[4] / 2)),
            ca.vertcat(ca.sin(q[5] / 2), 0, 0, ca.cos(q[5] / 2))]
    return rb.quat_product(rb.quat_product(axes[0], axes[1]), axes[2])

  def full(self, q):
    return ca.vertcat(q[:3], self.turn(q), q[6:])

  def points(self, q):
    return self.robot.frame_positions(self.full(q))

  def twist(self, q, v):
    """Velocity of the base in its own frame."""
    sp, cp, sr, cr = ca.sin(q[4]), ca.cos(q[4]), ca.sin(q[5]), ca.cos(q[5])
    spin = ca.vertcat(v[5] - sp * v[3], cr * v[4] + sr * cp * v[3],
                      -sr * v[4] + cr * cp * v[3])
    return ca.vertcat(rb.rotation(self.turn(q)).T @ v[:3], spin)

  def forces(self, q, v, a, pushes):
    """What the joints have to do, after six rows that must be zero."""
    twist = self.twist(q, v)
    rate = ca.jtimes(twist, q, v) + ca.jtimes(twist, v, a)
    return self.robot.inverse_dynamics(
        self.full(q), ca.vertcat(twist, v[6:]), ca.vertcat(rate, a[6:]),
        {foot: (f, None) for foot, f in pushes.items()})

  def symbols(self, stance):
    x = ca.SX.sym('x', 2 * self.nv)
    u = ca.SX.sym('u', self.nv + 3 * len(stance))
    pushes = {foot: self.weight * u[self.nv + 3 * i:self.nv + 3 * i + 3]
              for i, foot in enumerate(stance)}
    return x, u, x[:self.nv], x[self.nv:], ACC * u[:self.nv], pushes

  def grip(self, q, v, a, stance):
    """Feet stay where they stood, up to a spring that closes gaps."""
    kp, rows = 1e3, []
    points, where = self.points(q), np.asarray(self.feet(self.stand))
    for foot in stance:
      p = points[foot]
      moving = ca.jtimes(p, q, v)
      acc = ca.jtimes(moving, q, v) + ca.jtimes(p, q, a)
      gap = p - ca.DM(where[:, FEET.index(foot)])
      # Over kp, as gaps in metres.
      rows.append((acc + 2 * np.sqrt(kp) * moving) / kp + gap)
    return rows

  def kind(self, name, stance, targets, effort_weight, friction=False,
           lifted=None, limits=False):
    """`targets(k)` gives weights and targets of the state per second, and
    `lifted` names a foot that must stay behind x = -0.1."""
    k = ca.SX.sym('k')
    x, u, q, v, a, pushes = self.symbols(stance)
    tau = self.forces(q, v, a, pushes)
    after = v + DT * a
    cost = [_errors(x, *targets(k), DT), np.sqrt(DT * effort_weight) * tau[6:]]
    if friction:
      for f in pushes.values():
        cost.append(np.sqrt(DT * 1e-2) * ca.vertcat(
            -f[2], f[0]**2 + f[1]**2 - (0.01 * f[2])**2))
    base = ca.vertcat(tau[:3], tau[3:6] / self.stand[2]) / self.weight
    rows = [base, *self.grip(q, v, a, stance)]
    if limits:
      rows.append(tau[6:])
    if lifted:
      rows.append(self.points(q)[lifted][0] + 0.1)
    return _kind(name, x, u, ca.vertcat(q + DT * after, after), cost, rows, k)

  def end(self, weights, target):
    x = ca.SX.sym('x', 2 * self.nv)
    return _kind('term', x, ca.SX.sym('u', 0), None,
                 [_errors(x, weights, target)])

  def ode(self, stance):
    x, u, _, v, a, _ = self.symbols(stance)
    return ca.Function('ode', [x, u], [ca.vertcat(v, a)])

  def still(self, stance):
    """Controls that push up evenly."""
    share = [0.0, 0.0, 1.0 / len(stance)]
    return np.array([0.0] * self.nv + share * len(stance))


def _errors(x, weights, target, scale=1.0):
  """Residuals of a weighted square distance. Targets may be expressions."""
  return ca.vertcat(*(np.sqrt(scale * w) * (x[i] - t) for i, (w, t) in
                      enumerate(zip(weights, target)) if w > 0))


def solo_yoga(instance):
  steps = 400
  three = ('FR_FOOT', 'HL_FOOT', 'HR_FOOT')
  # (first step, feet on the ground, foot that is held back)
  phases = [(0, FEET, None), (200, three, None), (240, three, 'FL_FOOT'),
            (270, ('FR_FOOT', 'HR_FOOT'), 'FL_FOOT'), (350, three, 'FL_FOOT')]

  def build():
    solo = Solo()
    nv, home = solo.nv, np.concatenate([solo.stand, np.zeros(solo.nv)])
    draws = np.random.default_rng(1515).uniform(
        [10, -20], [50, 20], (instance + 1, 2))
    dip, twist = np.deg2rad(draws[-1])
    weights = np.full(2 * nv, 1e-2)
    weights[2:5] = 2.0, 2.0, 4.0

    def targets(k):
      """The trunk bobs up and down, twists and dips from 1 s to 1.5 s, and
      then leans back."""
      target, early, late = list(home), k < 100, k >= 150
      target[2] = home[2] * (1 + 1.1 * ca.sin(3.0 * DT * k))
      target[3] = ca.if_else(ca.logic_or(early, late), 0.0, twist)
      target[4] = ca.if_else(early, 0.0, ca.if_else(late, np.deg2rad(-20), dip))
      return weights, target

    kinds = [solo.kind(f'phase{i}', stance, targets, 1e-1, lifted=lifted)
             for i, (_, stance, lifted) in enumerate(phases)]
    last, final = np.full(2 * nv, 1e-1), home.copy()
    last[4], final[4] = 4.0, np.deg2rad(-25)
    kinds.append(solo.end(last, final))
    stages = Stages()
    for k in range(steps):
      phase = max(i for i, p in enumerate(phases) if k >= p[0])
      zeros = [0.0] * (6 + 3 * len(phases[phase][1]))
      held = phases[phase][2] is not None
      stages.add(phase, x_guess=home, u_guess=solo.still(phases[phase][1]),
                 c_lower=zeros + [-INF] * held, c_upper=zeros + [0.0] * held)
    stages.add(len(phases), x_guess=home, u_guess=[], c_lower=[], c_upper=[])
    return Built(kinds, [stages.data(kinds, home)],
                 [*(solo.ode(p[1]) for p in phases), None], DT)
  return Staged(f'solo_yoga_{instance}', 'proxddp', build, source=SOURCE)


def solo_stand():
  steps, hind = 400, FEET[2:]
  phases = [(0, FEET), (90, hind), (150, hind)]

  def build():
    solo = Solo()
    nv, home = solo.nv, np.concatenate([solo.stand, np.zeros(solo.nv)])
    tilted, up = home.copy(), home.copy()
    tilted[4] = up[4] = np.deg2rad(-88)
    leg = {name: 6 + i for i, name in enumerate(
        b.name for b in solo.robot.joints)}
    front = [leg[a] for a in ('FL_HFE', 'FL_KFE', 'FR_HFE', 'FR_KFE')]
    back = [leg[a] for a in ('HL_HFE', 'HL_KFE', 'HR_HFE', 'HR_KFE')]
    up[front], up[back] = [1.7, -0.6] * 2, [1.4, 0.2] * 2
    weights = np.ones((3, 2 * nv))
    weights[:, :nv] = 1e-3
    weights[:, :3] = 0.0
    weights[1:, 4] = 1.0
    weights[2, back], weights[2, front] = 10.0, 1.0
    goals = [home, tilted, up]
    kinds = [solo.kind(f'phase{i}', stance, lambda k, i=i: (weights[i], goals[i]),
                       1e-4, friction=True, limits=True)
             for i, (_, stance) in enumerate(phases)]
    last = np.full(2 * nv, 1e-2)
    last[:3], last[4], last[back], last[front] = 0.0, 1.0, 10.0, 1.0
    kinds.append(solo.end(last, up))
    stages = Stages()
    for k in range(steps):
      phase = max(i for i, p in enumerate(phases) if k >= p[0])
      zeros = [0.0] * (6 + 3 * len(phases[phase][1]))
      stages.add(phase, x_guess=goals[phase],
                 u_guess=solo.still(phases[phase][1]),
                 c_lower=[*zeros, *-solo.effort], c_upper=[*zeros, *solo.effort])
    stages.add(len(phases), x_guess=up, u_guess=[], c_lower=[], c_upper=[])
    return Built(kinds, [stages.data(kinds, home)],
                 [*(solo.ode(p[1]) for p in phases), None], DT)
  return Staged('solo_stand', 'proxddp', build, source=SOURCE)


ALL = [ur5_reach, ur10_throw, solo_stand,
       lambda: [ur5_slalom(i) for i in range(8)],
       lambda: [solo_yoga(i) for i in range(4)]]
