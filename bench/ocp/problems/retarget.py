"""Motions of one robot that another one has to follow as well as it can.

The references are our own solutions of other problems, checked at 1e-6, scaled
and written down in retarget.json by record_retarget.py. The follower cannot
reach them exactly: its legs or arms are too short, its joints stop earlier, or
its own body is in the way. What it must satisfy are its dynamics, torques, joint
limits, contacts on a fixed schedule and friction, as in whole_body.py. Where it
puts its feet is part of the cost.

  anymal_retarget   ANYmal B copies the jump of Go2, twice as large. Held out.
  g1_retarget       The hands follow those of two UR5 arms that swap sides, with
                    the soles planted and clear of its own body, as in
                    collision.py.

Instances differ in the starting guess: @0 stays at the first state, @1 is the
reference copied as well as inverse kinematics can.
"""

import json
import pathlib

import casadi as ca
import numpy as np

import rigid_body as rb
from model import Staged
from problems import collision, whole_body
from problems.whole_body import ALL_FEET

FILE = pathlib.Path(__file__).resolve().parent.parent / 'retarget.json'
TERMS = 14


def basis(s, lib):
  """A line and sines that vanish at both ends, for s in [0, 1]."""
  return [1.0, s] + [lib.sin(np.pi * j * s) for j in range(1, TERMS + 1)]


class Reference:
  """Points over time as a short series, so that it is a formula in the stage
  number."""

  def __init__(self, name):
    values = np.array(json.loads(FILE.read_text())[name])
    grid = np.linspace(0, 1, len(values))
    table = np.array([basis(s, np) for s in grid])
    # The first and last value exactly, the rest by least squares.
    self.weights = np.zeros((len(table[0]), values.shape[1]))
    self.weights[0], self.weights[1] = values[0], values[-1] - values[0]
    rest = values - table[:, :2] @ self.weights[:2]
    self.weights[2:] = np.linalg.lstsq(table[:, 2:], rest, rcond=None)[0]
    self.error = np.abs(table @ self.weights - values).max()

  def at(self, s):
    return np.array(basis(s, np)) @ self.weights

  def symbol(self, k, horizon):
    return ca.DM(self.weights).T @ ca.vertcat(*basis(k / horizon, ca))


def _retarget(name, make, reference, scale, phases):
  """The reference holds the base position, its rotation vector, and four feet."""
  def build():
    robot, horizon = make(), sum(steps for _, steps in phases)
    ref = Reference(reference)
    ref.weights[:, :3] *= scale
    ref.weights[:, 6:] *= scale
    # Feet start where they stand; their displacements are followed. The trunk
    # is followed in absolute height, which the legs may not allow.
    ref.weights[0, 6:] = robot.standing_feet.T.ravel()
    x0 = np.concatenate([robot.stand, np.zeros(robot.nv)])

    def timed(k):
      want = ref.symbol(k, horizon)
      quat = rb.quat_exp(want[3:6])
      back = ca.vertcat(-quat[:3], quat[3])

      def cost(x):
        points = robot.robot.frame_positions(x[:robot.nq])
        feet = ca.vertcat(*(points[f.frame] for f in robot.feet))
        return [2 * (x[:3] - want[:3]),
                2 * rb.quat_product(back, x[3:7])[:3],
                3 * (feet - want[6:]), 0.05 * (x[7:robot.nq] - robot.posture),
                0.03 * x[robot.nq:]]
      return cost

    def copied(s):
      want = ref.at(s)
      turn = np.asarray(ca.DM(rb.quat_exp(ca.DM(want[3:6])))).ravel()
      height = min(want[2], 1.05 * robot.height)
      feet = want[6:].reshape(4, 3).T
      try:
        q = robot.place([*want[:2], height], turn, feet)
      except AssertionError:  # Out of reach: closer to the feet.
        q = robot.place([*feet[:2].mean(axis=1), 0.8 * robot.height
                         + feet[2].mean()], turn, feet)
      return np.concatenate([q, np.zeros(robot.nv)])
    return whole_body.build_legged(
        robot, phases, x0, x0, timed=timed, guesses=[lambda s: x0, copied])
  return Staged(name, 'retarget', build, quaternions=[3], num_instances=2,
                source='example-robot-data')


def anymal_retarget():
  return _retarget('anymal_retarget', whole_body.anymal, 'go2_jump', 2.0,
                   [(ALL_FEET, 18), ((), 14), (ALL_FEET, 18)])


def g1_retarget():
  def build():
    robot, clear, horizon = whole_body.g1(), collision.g1_scene(head=True), 50
    ref = Reference('arms_cross')
    ref.weights *= 0.7
    ref.weights[0] += [0.28, 0.0, 0.70] * 2
    start = robot.stand.copy()
    joints = [b.name for b in robot.robot.joints]
    for side, out in (('left', 1), ('right', -1)):
      start[7 + joints.index(f'{side}_shoulder_roll_joint')] = 0.35 * out
    x0 = np.concatenate([start, np.zeros(robot.nv)])
    hands = lambda x: ca.vertcat(*(collision.hand_position(
        clear.robot.frame_poses(x[7:robot.nq], (rb.rotation(x[3:7]), x[:3])),
        side) for side in ('left', 'right')))

    def timed(k):
      want = ref.symbol(k, horizon)
      stay = robot.pose_cost(robot.stand, base=0.3, angle=0.3, joints=0.03,
                             speed=0.05)
      return lambda x: [5 * (hands(x) - want), *stay(x)]
    q = ca.SX.sym('q', robot.nq)
    miss = ca.Function('miss', [q], [
        hands(q), ca.jacobian(hands(q), q[7:])])
    at, path = start.copy(), []
    for i in range(horizon + 1):  # Arms only, and through the body if need be.
      for _ in range(30):
        value, slope = (np.asarray(a) for a in miss(at))
        slope[:, :12] = 0
        r = value.ravel() - ref.at(i / horizon)
        at[7:] -= slope.T @ np.linalg.solve(slope @ slope.T + 1e-3 * np.eye(6), r)
        at[7:] = np.clip(at[7:], [b.lower for b in robot.robot.joints],
                         [b.upper for b in robot.robot.joints])
      path.append(np.concatenate([at, np.zeros(robot.nv)]))
    return whole_body.build_legged(
        robot, [((0, 1), horizon)], x0, x0, more=clear.separation, timed=timed,
        guesses=[lambda s: x0, lambda s: path[round(s * horizon)]])
  return Staged('g1_retarget', 'retarget', build, quaternions=[3],
                num_instances=2, source='Unitree G1 (BSD-3-Clause), '
                'example-robot-data')


ALL = [anymal_retarget, g1_retarget]
