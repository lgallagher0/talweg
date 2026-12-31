"""Robots that have to stay clear of obstacles, of each other and of themselves.

Every robot is a set of capsules that enclose its meshes, and every obstacle is a
capsule too. Each pair gives one inequality per node, with the exact distance:
see capsules.py. Its curvature jumps where a closest point reaches an end, its
gradient jumps for parallel axes, and vanishes where two axes cross.

Instances of a problem differ in the starting guess only:

  @0  The planned one: through points that are clear of everything. For go2_bar
      these are the planned steps instead, where a calf still touches a thigh.
  @1  A straight line in the joint angles, through whatever is in the way.
  @2  Staying where it starts.

In these an answer can jump through an obstacle from one node to the next. In
arm_shelf_safe, arms_cross_safe and go2_bar_safe it cannot: the speed of every
capsule is limited, and at the nodes it keeps the distance that it could lose
until half a step later (capsules.Guarded). The arms also take twice as many steps
of half the length. The limits are 0.8, 1 and 2 m/s, the distances 10, 12.5 and 20
mm, and 25 mm between two arms.

Arms use inverse dynamics: controls are joint accelerations, and torques are
inequalities. Between two nodes accelerations are held, so the motion is exact.
"""

import dataclasses
import functools

import casadi as ca
import numpy as np

import capsules
import rigid_body as rb
from capsules import Capsule
from model import INF, Built, StageKind, Staged, Stages
from problems import whole_body

ACC = 10.0  # Controls are accelerations in units of this, rad/s^2.


# Arms on fixed bases.


@dataclasses.dataclass
class Mount:
  """Where an arm is bolted down: a position, and an angle about z."""
  position: tuple = (0.0, 0.0, 0.0)
  yaw: float = 0.0

  @property
  def pose(self):
    c, s = np.cos(self.yaw), np.sin(self.yaw)
    return ca.sparsify(ca.DM([[c, -s, 0], [s, c, 0], [0, 0, 1]])), ca.DM(
        self.position)


class Arms:
  """One or more arms, as one system. x = [angles, rates] of all of them."""

  def __init__(self, robot, mounts, tool, obstacles=(), torque_share=0.8,
               speed_share=0.8):
    names = capsules.robot_capsules(robot)
    links = tuple({c.link: None for c in names.values()} | {tool: None})
    self.robot_name = robot
    self.robot, self.tool, self.mounts = getattr(rb, robot)(links), tool, mounts
    self.one, self.n = self.robot.nj, self.robot.nj * len(mounts)
    joints = self.robot.joints * len(mounts)
    get = lambda key: np.array([getattr(b, key) for b in joints])
    self.torque = torque_share * get('effort')
    self.speed = speed_share * get('speed')
    self.lower, self.upper = get('lower'), get('upper')
    # Capsules of every arm, then obstacles.
    self.names = [(i, name) for i in range(len(mounts)) for name in names]
    self.parts = [names[name] for _, name in self.names] + list(obstacles)
    self.obstacles = range(len(self.names), len(self.parts))
    own = [(self.names.index((i, a)), self.names.index((i, b)))
           for i in range(len(mounts)) for a, b in capsules.robot_pairs(robot)]
    self.pairs = own
    self.guard = None  # (speed, dt) for capsules.Guarded.

  def index(self, arm, name):
    return self.names.index((arm, name))

  def frames(self, x):
    return [self.robot.frame_poses(x[i * self.one:(i + 1) * self.one], m.pose)
            for i, m in enumerate(self.mounts)]

  def points(self, x):
    """End points of all capsules, as Separation wants them."""
    frames, out = self.frames(x), []
    for (arm, _), part in zip(self.names, self.parts):
      out += capsules.ends(part, frames[arm])
    for i in self.obstacles:
      out += capsules.ends(self.parts[i], {})
    return ca.vertcat(*out)

  def torques(self, q, v, a):
    out = []
    still = ca.SX(6, 1)
    for i, m in enumerate(self.mounts):
      at = slice(i * self.one, (i + 1) * self.one)
      half = m.yaw / 2
      base = ca.DM([*m.position, 0, 0, np.sin(half), np.cos(half)])
      out.append(self.robot.inverse_dynamics(
          ca.vertcat(base, q[at]), ca.vertcat(still, v[at]),
          ca.vertcat(still, a[at]))[6:])
    return ca.vertcat(*out)

  @functools.cached_property
  def separation(self):
    plain = capsules.Separation(2 * self.n, self.parts, self.points, self.pairs)
    if not self.guard:
      return plain
    speed, dt = self.guard
    # Parts of one arm get none: they may come close, but cannot swap sides, since
    # both move at most speed * dt = 2.5 cm and are 7 cm thick or more together.
    arm = lambda i: self.names[i][0] if i < len(self.names) else None
    margins = [speed * dt / 2 * (0 if arm(i) == arm(j) else
                                 2 if arm(j) is not None else 1)
               for i, j in self.pairs]
    return capsules.Guarded(
        plain, 2 * self.n, self.parts, self.points,
        lambda x: ca.vertcat(x[self.n:], ca.SX(self.n, 1)), self.pairs, speed,
        margins)

  @functools.cached_property
  def gaps(self):
    """Clearances of all pairs, as a function of the angles."""
    x = ca.MX.sym('x', 2 * self.n)
    f = ca.Function('gaps', [x], [self.separation.values(x)])
    return lambda q: np.asarray(f(np.concatenate([q, 0 * q]))).ravel()

  def goal_rows(self, x, goals):
    """`goals` lists (position, rotation or None) of each arm's tool. Returns
    equalities, and rows that must be positive."""
    rows, positive = [], []
    for frame, (position, turn) in zip(self.frames(x), goals):
      rot, pos = frame[self.tool]
      rows.append(pos - ca.DM(position))
      if turn is not None:
        # The rotation vector if it is small. Also zero half a turn away, where
        # its derivative has rank one, so less than a quarter turn is allowed.
        off = ca.DM(turn).T @ rot
        rows.append(ca.vertcat(off[2, 1] - off[1, 2], off[0, 2] - off[2, 0],
                               off[1, 0] - off[0, 1]) / 2)
        positive.append(ca.trace(off) - 1)
    return ca.vertcat(*rows), ca.vertcat(ca.SX(0, 1), *positive)

  def posture(self, goals, near, tries=5):
    """The angles closest to `near` that reach the goals and are clear of
    everything, as far as IPOPT finds them from a few starts."""
    clear = 0.002 if self.guard else 0.01  # On top of any margins.
    q, near = ca.MX.sym('q', self.n), np.asarray(near, float)
    x = ca.vertcat(q, ca.MX.zeros(self.n))
    sym = ca.SX.sym('x', 2 * self.n)
    goal, turned = ca.Function('goal', [sym], self.goal_rows(sym, goals))(x)
    gaps = ca.vertcat(turned, self.separation.values(x))
    solver = ca.nlpsol('posture', 'ipopt', {
        'x': q, 'f': ca.sumsqr(q - near), 'g': ca.vertcat(goal, gaps)}, {
            'ipopt.hessian_approximation': 'limited-memory',
            'print_time': False, 'ipopt.print_level': 0, 'ipopt.sb': 'yes',
            'ipopt.tol': 1e-9, 'ipopt.max_iter': 200})
    lower = [0.0] * goal.numel() + [clear] * gaps.numel()
    upper = [0.0] * goal.numel() + [INF] * gaps.numel()
    random, best = np.random.default_rng(0), None
    for trial in range(tries):
      found = solver(x0=near + 0.15 * trial * random.uniform(-1, 1, self.n),
                     lbx=self.lower + 0.05, ubx=self.upper - 0.05, lbg=lower,
                     ubg=upper)
      if solver.stats()['success'] and (best is None or found['f'] < best['f']):
        best = found
    assert best is not None, 'no posture found'
    return np.asarray(best['x']).ravel()

  def kinds(self, goals, dt):
    n = self.n
    x, u = ca.SX.sym('x', 2 * n), ca.SX.sym('u', n)
    q, v, a = x[:n], x[n:], ACC * u
    load = self.torques(q, v, a) / self.torque
    after = ca.vertcat(q + dt * v + dt**2 / 2 * a, v + dt * a)
    run = StageKind(
        'run', 2 * n, n, ca.SX.sym('k'), ca.vertcat(x, u), after,
        np.sqrt(dt) * ca.vertcat(0.3 * load, 0.3 * u, 0.5 * v), None, load,
        more=self.separation)
    x = ca.SX.sym('x', 2 * n)
    goal, turned = self.goal_rows(x, goals)
    term = StageKind(
        'term', 2 * n, 0, ca.SX.sym('k'), x, None, ca.SX(0, 1), None,
        ca.vertcat(turned, goal, x[n:]), more=self.separation)
    return [run, term]

  def built(self, start, goals, guesses, horizon, dt):
    """`guesses` are functions of s in [0, 1] to angles."""
    n, count = self.n, self.separation.size
    kinds = self.kinds(goals, dt)
    x0 = np.concatenate([start, np.zeros(n)])
    rows = kinds[1].constraints.numel()
    instances = []
    for guess in guesses:
      out = Stages()
      for k in range(horizon + 1):
        last = k == horizon
        ahead, back = (guess(np.clip(k / horizon + d, 0, 1))
                       for d in (0.5 / horizon, -0.5 / horizon))
        lower = [0.0] * rows if last else [-1.0] * n
        upper = [1.0] * n
        if last:
          turned = sum(turn is not None for _, turn in goals)
          upper = [INF] * turned + [0.0] * (rows - turned)
        out.add(int(last),
                x_lower=np.concatenate([self.lower, -self.speed]),
                x_upper=np.concatenate([self.upper, self.speed]),
                # The first state is given, so its distances say nothing.
                c_lower=lower + [0.0 if k else -INF] * count,
                c_upper=upper + [INF] * count,
                x_guess=np.concatenate([guess(k / horizon), (ahead - back) / dt]),
                u_guess=0.0)
      instances.append(out.data(kinds, x0))
    x, u = ca.SX.sym('x', 2 * n), ca.SX.sym('u', n)
    ode = ca.Function('ode', [x, u], [ca.vertcat(x[n:], ACC * u)])
    return Built(kinds, instances, [ode, None], dt)


def through(*points):
  """A guess that visits points at equal intervals."""
  points = np.array(points)

  def guess(s):
    at = s * (len(points) - 1)
    i = min(int(at), len(points) - 2)
    w = at - i
    w = w * w * (3 - 2 * w)  # At rest in each.
    return (1 - w) * points[i] + w * points[i + 1]
  return guess


def straight(a, b):
  return lambda s: (1 - s) * a + s * b


def bar(start, end, radius):
  return Capsule('', tuple(map(float, start)), tuple(map(float, end)), radius)


# Hand forwards, with the fingers opening sideways. That makes it parallel to the
# bars of the rack, so near the goal the closest points can jump along it.
FORWARD = np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])


# Steps and their length: as is, and where nothing can jump.
GRID = {False: (50, 0.05), True: (100, 0.025)}


def shelf_scene():
  """A rack of three boards, each a row of bars, in front of the arm."""
  bars = [bar((x, -0.4, z), (x, 0.4, z), 0.015)
          for z in (0.35, 0.60, 0.85) for x in (0.54, 0.68)]
  arms = Arms('panda', [Mount()], 'panda_hand_tcp', bars)
  arms.pairs = arms.pairs + [
      (arms.index(0, name), i) for name in (
          'fingers', 'hand', 'link7', 'link6', 'link5_1', 'link5_0')
      for i in arms.obstacles]
  return arms


def arm_shelf(safe=False):
  """From one compartment of a rack to the one below: out, down and in again."""
  def build():
    arms = shelf_scene()
    # The hand has 15 mm to spare on either side.
    arms.guard = (0.8, 0.025) if safe else None
    home = [0.0, -0.3, 0.0, -2.2, 0.0, 2.5, 0.785]
    hand = lambda x, y, z: [((x, y, z), FORWARD)]
    goal = hand(0.62, 0.05, 0.48)
    start = arms.posture(hand(0.62, -0.05, 0.72), home)
    end = arms.posture(goal, start)
    outside_high = arms.posture(hand(0.42, -0.05, 0.72), start)
    outside_low = arms.posture(hand(0.42, 0.05, 0.48), end)
    return arms.built(start, goal, [
        through(start, outside_high, outside_low, end), straight(start, end),
        lambda s: start], *GRID[safe])
  return _arms('arm_shelf' + '_safe' * safe, build, 'Franka Panda (Apache-2.0)')


def cross_scene():
  beam = bar((-0.6, 0, 0.75), (0.6, 0, 0.75), 0.03)
  arms = Arms('ur5', [Mount((-0.5, 0, 0)), Mount((0.5, 0, 0), np.pi)], 'tool0',
              [beam])
  reach = ('upper_arm', 'forearm', 'wrist_1', 'wrist_2', 'wrist_3')
  arms.pairs = arms.pairs + [(arms.index(0, a), arms.index(1, b))
                             for a in reach for b in reach]
  arms.pairs += [(arms.index(i, a), arms.obstacles[0]) for i in (0, 1)
                 for a in reach[1:]]
  return arms


def arms_cross(safe=False):
  """Two arms that face each other reach past one another and swap sides, under a
  beam that keeps them from passing one above the other."""
  def build():
    arms = cross_scene()
    arms.guard = (1.0, 0.025) if safe else None
    side, past, near = 0.3, 0.2, [0.0, -1.2, 1.6, -0.4, 0.0, 0.0]
    hands = lambda x, y, z: [((x, y, z), None), ((-x, -y, z), None)]
    goal = hands(past, -side, 0.3)
    start = arms.posture(hands(past, side, 0.3), near * 2)
    end = arms.posture(goal, start)
    # Both draw back before they turn.
    back = [arms.posture(hands(-0.15, y, 0.35), at)
            for y, at in ((side, start), (-side, end))]
    return arms.built(start, goal, [
        through(start, *back, end), straight(start, end), lambda s: start],
                      *GRID[safe])
  return _arms('arms_cross' + '_safe' * safe, build, 'Universal Robots UR5 (BSD-3-Clause)')


def _arms(name, build, source):
  return Staged(name, 'collision', build, num_instances=3,
                source=source + ', example-robot-data')


# Legged robots, with the models and schedules of whole_body.py.


class Clear:
  """The capsules of a legged robot, some obstacles, and pairs of them."""

  def __init__(self, robot, legged, pairs, obstacles=(), guard=None):
    """`pairs` holds names of capsules, or numbers of obstacles."""
    self.legged, self.robot = legged, capsules.robot_model(robot)
    self.robot_name, self.obstacles, self.named = robot, obstacles, pairs
    names = capsules.robot_capsules(robot)
    used = dict.fromkeys(n for pair in pairs for n in pair)
    self.names = list(used)
    self.parts = [names[n] if isinstance(n, str) else obstacles[n]
                  for n in used]
    self.pairs = [tuple(map(self.names.index, pair)) for pair in pairs]
    self.separation = capsules.Separation(legged.nx, self.parts, self.points,
                                          self.pairs)
    if guard:
      speed, margin = guard
      nq = legged.nq

      def rate(x):
        turn = rb.quat_product(x[3:7], ca.vertcat(x[nq + 3:nq + 6] / 2, 0))
        return ca.vertcat(rb.rotation(x[3:7]) @ x[nq:nq + 3], turn,
                          x[nq + 6:], ca.SX(legged.nv, 1))
      self.separation = capsules.Guarded(
          self.separation, legged.nx, self.parts, self.points, rate, self.pairs,
          speed, [margin if isinstance(b, int) else 0.0 for _, b in pairs])
    x = ca.MX.sym('x', legged.nx)
    self.gaps = ca.Function('gaps', [x], [self.separation.values(x)])

  def points(self, x):
    nq = self.legged.nq
    poses = self.robot.frame_poses(x[7:nq], (rb.rotation(x[3:7]), x[:3]))
    return ca.vertcat(*(p for part in self.parts
                        for p in capsules.ends(part, poses)))


def go2_scene(guard=None):
  beam = bar((0.50, -0.4, 0.33), (0.50, 0.4, 0.33), 0.02)
  pole = bar((0.27, -0.4, 0.05), (0.27, 0.4, 0.05), 0.02)
  legs, low = ('FL_', 'FR_', 'RL_', 'RR_'), ('calf', 'foot')
  pairs = [(b, 0) for b in ('base_0', 'base_1', *(
      leg + part for leg in legs for part in ('thigh', 'calf')))]
  pairs += [(leg + part, 1) for leg in legs for part in ('thigh', *low)]
  pairs += [('base_0', 1), ('base_1', 1)]
  for left, right in (('FL_', 'FR_'), ('RL_', 'RR_'), ('FL_', 'RL_'),
                      ('FR_', 'RR_')):
    pairs += [(left + a, right + b) for a in low for b in low]
    if left != 'RL_' and right != 'FR_':
      pairs += [(left + a, right + 'thigh') for a in low]
  pairs += [(f'base_{i}', leg + a) for i in (0, 1)
            for leg in (('FR_', 'RR_') if i == 0 else ('FL_', 'RL_'))
            for a in low]
  return Clear('go2', whole_body.go2(), pairs, [beam, pole], guard)


def go2_bar(safe=False):
  """Trots under a bar that is lower than its back when it stands, and over a pole
  on the ground. A leg that starts on the wrong side of the pole has to be lifted
  over it."""
  def build():
    robot = whole_body.go2()
    # 2 m/s times 0.02 s / 2. Legs of twice that relative speed move 8 cm in a
    # step, less than the 9.2 cm it takes two of them to swap sides.
    clear = go2_scene((2.0, 0.02) if safe else None)
    rest, distance = np.zeros(robot.nv), 0.36
    target = robot.stand.copy()
    target[0] += distance

    swing, double, first = 11, 3, 8
    lowest, steps = 0.185, 6 + first + 4 * (swing + double)

    def easy(s):
      """The planned steps, with feet lifted over the pole."""
      feet, k = robot.standing_feet.copy(), s * steps
      for i in range(4):
        w = np.clip((k - first - i * (swing + double)) / swing, 0, 1)
        for foot in (whole_body.PAIR_B, whole_body.PAIR_A)[i % 2]:
          feet[0, foot] += w * distance / 2
          feet[2, foot] += 0.13 * np.sin(np.pi * w)
      height = robot.height + (lowest - robot.height) * min(1, 5 * s)
      base = np.array([distance * s, 0, height])
      return np.concatenate([robot.place(base, whole_body._yaw(0), feet), rest])

    def line(s):
      return np.concatenate([(1 - s) * robot.stand + s * target, rest])
    phases = [(whole_body.ALL_FEET, first)]
    for pair in (whole_body.PAIR_A, whole_body.PAIR_B) * 2:
      phases += [(pair, swing), (whole_body.ALL_FEET, double)]
    phases.append((whole_body.ALL_FEET, 6))
    end = easy(1.0)[:robot.nq]
    return whole_body.build_legged(
        robot, phases, line(0), end, more=clear.separation,
        cost=robot.pose_cost(target, base=0.5, joints=0.1),
        guesses=[easy, line, lambda s: line(0)])
  return _legged('go2_bar' + '_safe' * safe, build, 'Unitree Go2 (MPL-2.0)')


def _g1_pairs():
  pairs = []
  for side in ('left_', 'right_'):
    for part in ('forearm', 'hand'):
      pairs += [(side + part, other) for other in (
          'torso_0', 'torso_1', 'pelvis', 'left_thigh_0', 'right_thigh_0')]
    pairs.append((side + 'hand', side + 'hip'))
    pairs.append((side + 'upper_arm', 'torso_0' if side == 'right_' else 'torso_1'))
  arm = ('upper_arm', 'forearm', 'hand')
  pairs += [('left_' + a, 'right_' + b) for a in arm for b in arm]
  pairs += [('left_' + a, 'right_' + a) for a in ('thigh_0', 'shin', 'foot')]
  return pairs + [('left_thigh_1', 'right_thigh_1')]


def g1_scene(head=False):
  """Hands that stay low do not need the pairs with the head; check_motion.py
  tests them all the same."""
  pairs = _g1_pairs()
  if head:
    pairs += [(side + part, 'head') for side in ('left_', 'right_')
              for part in ('upper_arm', 'forearm', 'hand')]
  return Clear('g1', whole_body.g1(), pairs)


def _g1_posture(robot, clear, goals, near, tries=6):
  """A state at rest with both soles where they stand and hands at `goals`,
  clear of everything."""
  q, sym = ca.MX.sym('q', robot.nq), ca.SX.sym('q', robot.nq)
  still = ca.SX(robot.nv, 1)
  poses = clear.robot.frame_poses(sym[7:], (rb.rotation(sym[3:7]), sym[:3]))
  rows = [ca.sumsqr(sym[3:7]) - 1]
  _, at = robot.foot_rows(ca.vertcat(sym, still), ())
  _, stand = robot.foot_rows(ca.vertcat(ca.DM(robot.stand), still), ())
  rows += [ca.vertcat(*at) - ca.vertcat(*stand)]
  # The soles' positions are those of the stand; so is their heading.
  for foot in robot.feet:
    rows.append(robot.robot.frame_axes(sym[:robot.nq], foot.frame)[1, 0])
  rows += [hand_position(poses, side) - ca.DM(p) for side, p in goals.items()]
  equal = ca.Function('equal', [sym], [ca.vertcat(*rows)])(q)
  gaps = clear.gaps(ca.vertcat(q, ca.MX.zeros(robot.nv)))
  joints = robot.robot.joints
  # Weight over the feet.
  low = np.array([-0.05, -0.05, 0.5, -1, -1, -1, 0] + [b.lower for b in joints])
  high = np.array([0.08, 0.05, 1.0, 1, 1, 1, 1] + [b.upper for b in joints])
  solver = ca.nlpsol('posture', 'ipopt', {
      'x': q, 'f': ca.sumsqr(q - near), 'g': ca.vertcat(equal, gaps)}, {
          'ipopt.hessian_approximation': 'limited-memory', 'print_time': False,
          'ipopt.print_level': 0, 'ipopt.sb': 'yes', 'ipopt.max_iter': 300})
  random, best = np.random.default_rng(0), None
  for trial in range(tries):
    push = 0.15 * trial * random.uniform(-1, 1, robot.nq)
    push[:7] = 0
    found = solver(x0=near + push, lbx=low, ubx=high,
                   lbg=[0.0] * equal.numel() + [0.01] * gaps.numel(),
                   ubg=[0.0] * equal.numel() + [INF] * gaps.numel())
    if solver.stats()['success'] and (best is None or found['f'] < best['f']):
      best = found
  assert best is not None, 'no posture found'
  return np.asarray(best['x']).ravel()


PALM = np.array([0.08, 0.0, 0.0])


def hand_position(poses, side):
  """The middle of a palm, in the axes of the wrist."""
  rot, pos = poses[f'{side}_wrist_pitch_link']
  return pos + rot @ ca.DM(PALM)


def g1_arms_crossed():
  """Each hand goes to the other side, past its own torso and the other arm."""
  def build():
    robot = whole_body.g1()
    clear = g1_scene()
    rest = np.zeros(robot.nv)
    goals = {'left': np.array([0.22, -0.14, 0.86]),
             'right': np.array([0.22, 0.14, 0.86])}
    # From the hips, with the arms bent back a little.
    start = robot.stand.copy()
    joints = [b.name for b in robot.robot.joints]
    for side in ('left', 'right'):
      out = 1 if side == 'left' else -1
      start[7 + joints.index(f'{side}_shoulder_roll_joint')] = 0.35 * out
      start[7 + joints.index(f'{side}_elbow_joint')] = 0.9
    # First in front of the body, then past each other at different heights.
    front, middle = ({side: np.array([0.33, y * out, 0.88 + z * out])
                      for side, out in (('left', 1), ('right', -1))}
                     for y, z in ((0.15, 0.0), (0.0, 0.08)))
    front = _g1_posture(robot, clear, front, start)
    middle = _g1_posture(robot, clear, middle, front)
    end = _g1_posture(robot, clear, goals, middle)
    at = lambda q: np.concatenate([q, rest])
    path = through(start, front, middle, end)
    # What inverse kinematics finds from the start. The line there goes through
    # the pelvis.
    naive = _g1_posture(robot, clear, goals, start)

    def hands(x):
      poses = clear.robot.frame_poses(
          x[7:robot.nq], (rb.rotation(x[3:7]), x[:3]))
      return ca.vertcat(*(hand_position(poses, side) - ca.DM(p)
                          for side, p in goals.items()))
    return whole_body.build_legged(
        robot, [((0, 1), 50)], at(start), at(end), end_rows=hands,
        more=clear.separation, cost=robot.pose_cost(robot.stand, joints=0.1),
        guesses=[lambda s: at(path(s)),
                 lambda s: at(straight(start, naive)(s)), lambda s: at(start)])
  return _legged('g1_arms_crossed', build, 'Unitree G1 (BSD-3-Clause)')


def _legged(name, build, source):
  return Staged(name, 'collision', build, quaternions=[3], num_instances=3,
                source=source + ', example-robot-data')


# Who has to stay clear of what, for check_motion.py.
SCENES = {'arm_shelf': shelf_scene, 'arms_cross': cross_scene,
          'go2_bar': go2_scene, 'g1_arms_crossed': g1_scene}
SCENES['g1_retarget'] = lambda: g1_scene(head=True)  # In retarget.py.
SCENES |= {f'{name}_safe': SCENES[name]
           for name in ('arm_shelf', 'arms_cross', 'go2_bar')}

ALL = [arm_shelf, arms_cross, go2_bar, g1_arms_crossed,
       *(functools.partial(make, True)
         for make in (arm_shelf, arms_cross, go2_bar))]
