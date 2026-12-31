"""Sequences of related problems, as a controller would solve them.

Member i of a sequence, `<name>@<i>`, is the problem at time step i. Its initial
state comes from sequences.json, where record_sequences.py stored one closed
loop: the first control of each solution, applied to the model, plus random
disturbances. So every solver gets the same series whatever it answers, and the
members can also be solved on their own.

Every member starts cold: at rest where it is, with controls that hold it there.
Warm starts are up to the program that runs a sequence. All members share the
compiled functions, and only their numbers differ. In mpc_go2 the contact
schedule moves by one stage per member, so the kinds of stages do as well.
"""

import functools
import json
import pathlib

import casadi as ca
import numpy as np

import rigid_body as rb
from model import INF, Built, Staged, Stages
from problems import robots, whole_body

RECORDED = pathlib.Path(__file__).resolve().parent.parent / 'sequences.json'


class Sequence:
  """What a sequence is made of. Subclasses set these and define `stages`."""
  name = ''
  length = 40
  quaternions = ()
  horizon = 25
  dt = 0.02
  kinds = ()
  ode = ()
  start = ()

  def stages(self, i, x0):
    """The `Stages` of member i, starting from x0."""
    raise NotImplementedError

  def disturb(self, i, x, random):
    """The state that member i + 1 starts from, if the model says x."""
    raise NotImplementedError

  def data(self, i, x0):
    return self.stages(i, x0).data(self.kinds, x0)


class ArmTracking(Sequence):
  """A UR5 whose hand follows a circle with a ball in the way.

  x = [angles, rates, time]: the last one tells the cost where the hand should
  be."""
  name = 'mpc_arm6'
  loop = 1.6  # Seconds per turn.

  def __init__(self):
    arm, home = robots.ur5(), np.array(robots.UR5_HOME)
    n = self.n = arm.n
    x, u = ca.SX.sym('x', 2 * n + 1), ca.SX.sym('u', n)
    limits = 0.4 * arm.limits
    at = ca.SX.sym('q', n)
    tool = ca.Function('tool', [at], [arm.positions(at)[-1]])
    center = np.asarray(tool(home)).ravel()
    hold = ca.Function('hold', [at], [arm._bias_and_mass(
        at, ca.SX.zeros(n))[0] / limits])
    self.hold = lambda x0: np.clip(np.asarray(hold(x0[:n])).ravel(), -1, 1)
    phase = 2 * np.pi * x[2 * n] / self.loop
    target = ca.vertcat(center[0], center[1] + 0.15 * ca.sin(phase),
                        center[2] + 0.15 * (1 - ca.cos(phase)))
    hand = tool(x[:n])
    ball = center + [0.0, 0.17, 0.15]
    clear = ca.sumsqr(hand - ball) - 0.06**2
    acc = arm.forward_dynamics(x[:n], x[n:2 * n], u * limits)
    after = ca.vertcat(x[:n] + self.dt * x[n:2 * n] + self.dt**2 / 2 * acc,
                       x[n:2 * n] + self.dt * acc, x[2 * n] + self.dt)
    cost = [10 * (hand - target), 0.1 * (x[:n] - home), 0.05 * x[n:2 * n]]
    self.kinds = [
        whole_body._kind('run', x, u, after, [
            np.sqrt(self.dt) * ca.vertcat(*cost, 0.1 * u)], [clear]),
        whole_body._kind('term', x, ca.SX.sym('u', 0), None, cost, [clear])]
    self.ode = [ca.Function('ode', [x, u], [
        ca.vertcat(x[n:2 * n], acc, 1)]), None]
    self.start = np.concatenate([home, np.zeros(n + 1)])

  def stages(self, i, x0):
    out, n = Stages(), self.n
    limits = np.array([2.9] * n + [3.0] * n + [INF])
    for k in range(self.horizon + 1):
      guess = np.array(x0)
      guess[n:2 * n] = 0.0
      guess[2 * n] += k * self.dt
      out.add(int(k == self.horizon), x_lower=-limits, x_upper=limits,
              u_lower=-1.0, u_upper=1.0, c_lower=0.0 if k > 1 else -INF,
              c_upper=INF, x_guess=guess,
              u_guess=self.hold(x0) if k < self.horizon else 0.0)
    return out

  def disturb(self, i, x, random):
    x, n = np.array(x), self.n
    x[n:2 * n] += random.normal(0, 0.01, n)
    if i % 10 == 6:  # Something bumps into it.
      x[n:2 * n] += random.uniform(-0.4, 0.4, n)
    return x


class QuadrotorFlight(Sequence):
  """Flies past spheres in gusty wind, and hovers behind them."""
  name = 'mpc_quadrotor'
  quaternions = (3,)
  length = 60
  dt = whole_body.Quadrotor.dt

  def __init__(self):
    spheres = [((1.2, 0.2, 0.1), 0.45), ((2.5, -0.4, 0.3), 0.45),
               ((2.5, 1.0, -0.2), 0.4)]
    rest = whole_body.REST
    goal = [3.8, 0.2, 0.3, *whole_body._yaw(np.pi / 2), *rest]
    self.robot = whole_body.Quadrotor(spheres, goal)
    self.robot.weights.update(position=1.0)
    self.kinds = self.robot.kinds(False)
    self.ode = self.robot.built([], 1, False).ode
    self.start = np.array([0, 0, 0, *whole_body._yaw(0), *rest])

  def stages(self, i, x0):
    out = self.robot.stages(x0, self.horizon, False)
    still = np.array(x0)
    still[7:] = 0.0
    out.values['x_guess'] = [still] * (self.horizon + 1)
    # It takes a few steps to turn, so a gust may push it into the margin.
    for k in range(4):
      out.values['c_lower'][k] = [-INF] * len(self.robot.spheres)
    return out

  def disturb(self, i, x, random):
    x = np.array(x)
    x[7:10] += random.normal(0, 0.02, 3)
    x[10:13] += random.normal(0, 0.05, 3)
    if i % 12 == 7:
      x[7:10] += random.uniform(-0.8, 0.8, 3)
      x[10:13] += random.uniform(-1.5, 1.5, 3)
    return x


class TrottingQuadruped(Sequence):
  """Go2 trots at half a metre per second and gets pushed."""
  name = 'mpc_go2'
  quaternions = (3,)
  length = 52  # Two cycles of the gait.
  settle = 5  # Stages before clearance is asked for again.

  def __init__(self):
    legged = self.legged = whole_body.go2()
    self.dt = legged.dt
    cycle = [(whole_body.PAIR_A, 10), (whole_body.ALL_FEET, 3),
             (whole_body.PAIR_B, 10), (whole_body.ALL_FEET, 3)]
    phases = [(whole_body.ALL_FEET, 8)] + cycle * 4
    self.schedule = whole_body._schedule(phases)
    window = self.schedule[:self.length + self.horizon + 1]
    self.sets = list(dict.fromkeys(window))
    self.ends = list(dict.fromkeys(hold for _, hold in window))
    speed = np.zeros(legged.nv)
    speed[0] = 0.5

    def cost(x):
      q, v = x[:legged.nq], x[legged.nq:]
      return [2 * (q[2] - legged.height), 0.3 * q[1],
              rb.rotation_error(q[3:7], [0, 0, 0, 1]),
              0.3 * (q[7:] - legged.posture), 2 * (v[:3] - speed[:3]),
              0.5 * v[3:6], 0.01 * v[6:]]
    digits = lambda feet: ''.join(map(str, feet))
    self.kinds = [legged.kind(f'push{digits(a)}_hold{digits(b)}', a, b, cost)
                  for a, b in self.sets]
    self.kinds += [legged.kind(f'term_hold{digits(b)}', b, b, cost, True)
                   for b in self.ends]
    self.ode = [legged.ode(a) for a, _ in self.sets] + [None] * len(self.ends)
    self.start = np.concatenate([legged.stand, np.zeros(legged.nv)])

  def stages(self, i, x0):
    legged = self.legged
    plan = [(*s, self.sets.index(s)) for s in self.schedule]
    still = np.array(x0)
    still[legged.nq:] = 0.0

    def finish(stance, planted):
      return planted, planted, len(self.sets) + self.ends.index(planted)
    return legged.stages(
        plan, x0, self.horizon, lambda s: still, clearance=0.04,
        window=(i, i + self.horizon), finish=finish, settle=self.settle)

  def disturb(self, i, x, random):
    """Pushes, but only while no foot is about to land: a foot that must be on
    the ground and at rest in one step cannot make up for anything."""
    planted = [hold for _, hold in self.schedule[i + 1:i + 8]]
    if i % 6 != 3 or any(set(b) - set(a) for a, b in zip(planted, planted[1:])):
      return x
    legged, x = self.legged, np.array(x)
    v = x[legged.nq:]
    v[:3] += random.uniform(-0.25, 0.25, 3) * [1, 1, 0.3]
    v[3:6] += random.uniform(-0.6, 0.6, 3)
    x[legged.nq:] = legged.keep_planted(x, v, planted[0])
    return x


SEQUENCES = (ArmTracking, QuadrotorFlight, TrottingQuadruped)


@functools.lru_cache(None)
def recorded():
  return json.loads(RECORDED.read_text()) if RECORDED.exists() else {}


def _staged(cls):
  def build():
    sequence, starts = cls(), recorded()[cls.name]
    return Built(sequence.kinds,
                 [sequence.data(i, x0) for i, x0 in enumerate(starts)],
                 sequence.ode, sequence.dt)
  return Staged(cls.name, 'mpc', build, quaternions=cls.quaternions,
                num_instances=len(recorded().get(cls.name, [0, 0])))


ALL = [functools.partial(_staged, cls) for cls in SEQUENCES]
