"""Rigid-body dynamics of robots with a floating base, in CasADi.

Reads robots from the URDF files of the `example-robot-data` package and shares
no code with Pinocchio, which check_rigid_body.py compares it with. Conventions
are Pinocchio's:

  q = [position, quaternion (x, y, z, w), joint angles]
  v = [linear and angular velocity of the base in its own frame, joint rates]

Quaternions may be off the unit sphere while a solver iterates, and nothing here
divides by their length.
"""

import dataclasses
import pathlib
import xml.etree.ElementTree as ET

import casadi as ca
import numpy as np

G = 9.81


def robot_file(path):
  """A file of example-robot-data. The package itself does not import."""
  for root in pathlib.Path(np.__file__).parents:
    found = root / 'cmeel.prefix/share/example-robot-data/robots' / path
    if found.exists():
      return found
  raise FileNotFoundError(f'{path}: install example-robot-data')


# Quaternions.


def rotation(quat):
  """Body to world. Scales with |quat|^2."""
  x, y, z, w = (quat[i] for i in range(4))
  return ca.vertcat(
      ca.horzcat(w*w + x*x - y*y - z*z, 2 * (x*y - z*w), 2 * (x*z + y*w)),
      ca.horzcat(2 * (x*y + z*w), w*w - x*x + y*y - z*z, 2 * (y*z - x*w)),
      ca.horzcat(2 * (x*z - y*w), 2 * (y*z + x*w), w*w - x*x - y*y + z*z))


def quat_product(a, b):
  return ca.vertcat(a[3] * b[:3] + b[3] * a[:3] + ca.cross(a[:3], b[:3]),
                    a[3] * b[3] - ca.dot(a[:3], b[:3]))


def quat_exp(d):
  """The unit quaternion of a rotation vector.

  A series, because the formula has a square root at 0. Exact to rounding up to
  about one radian, and steps are far smaller.
  """
  s = ca.dot(d, d) / 4
  sinc, cosine, term = 0, 0, 1.0
  for i in range(8):
    cosine += term
    sinc += term / (2 * i + 1)
    term = -term * s / ((2 * i + 1) * (2 * i + 2))
  return ca.vertcat(sinc / 2 * d, cosine)


def rotation_error(quat, target):
  """Zero if both are the same rotation; the rotation vector if it is small."""
  conjugate = ca.vertcat(-ca.DM(target)[:3], ca.DM(target)[3])
  return 2 * quat_product(conjugate, quat)[:3]


def _skew(a):
  return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


# Robots.


def _floats(element, key):
  text = None if element is None else element.get(key)
  return np.array([float(a) for a in text.split()]) if text else np.zeros(3)


def _pose(element):
  """Rotation and position of an <origin>."""
  origin = element.find('origin')
  r, p, y = _floats(origin, 'rpy')
  cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p), np.sin(p),
                            np.cos(y), np.sin(y))
  rot = np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
                  [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                  [-sp, cp*sr, cp*cr]])
  rot[np.abs(rot) < 1e-15] = 0.0  # Keeps products with zeros out of the code.
  return rot, _floats(origin, 'xyz')


@dataclasses.dataclass
class Body:
  name: str  # Of its joint.
  parent: int  # Another body, or -1 for the base itself.
  rot: np.ndarray  # Pose of the joint in the parent.
  pos: np.ndarray
  axis: np.ndarray
  effort: float = 0.0
  lower: float = 0.0
  upper: float = 0.0
  speed: float = 0.0
  mass: float = 0.0
  moment: np.ndarray = None  # Mass times centre of mass.
  inertia: np.ndarray = None  # About the joint.


class Robot:
  """bodies[0] is the base; joint i of q moves bodies[i + 1]."""

  def __init__(self, path, frames, locked=None):
    """`frames` names the links wanted later. `locked` maps joints to angles."""
    root = ET.parse(robot_file(path)).getroot()
    locked = locked or {}
    links = {l.get('name'): l for l in root.findall('link')}
    children, has_parent = {}, set()
    for joint in root.findall('joint'):
      children.setdefault(joint.find('parent').get('link'), []).append(joint)
      has_parent.add(joint.find('child').get('link'))
    self.bodies, self.frames = [], {}

    def add_link(name, body, rot, pos):
      """Adds a link to a body, at a pose in it."""
      if name in frames:
        self.frames[name] = (body, rot, pos)
      inertial = links[name].find('inertial')
      if inertial is not None:
        self._add_inertia(self.bodies[body], inertial, rot, pos)
      # Pinocchio takes children in alphabetical order of their joints.
      for joint in sorted(children.get(name, []), key=lambda j: j.get('name')):
        r, p = _pose(joint)
        r, p, child = rot @ r, pos + rot @ p, joint.find('child').get('link')
        axis = _floats(joint.find('axis'), 'xyz')
        kind, key = joint.get('type'), joint.get('name')
        if kind == 'fixed':
          add_link(child, body, r, p)
        elif key in locked:
          k = _skew(axis)
          s, c = np.sin(locked[key]), np.cos(locked[key])
          add_link(child, body, r @ (np.eye(3) + s * k + (1 - c) * k @ k), p)
        else:
          assert kind in ('revolute', 'continuous'), kind
          limit = joint.find('limit')
          self.bodies.append(Body(
              key, body, r, p, axis, *(float(limit.get(a, 0)) for a in (
                  'effort', 'lower', 'upper', 'velocity')),
              moment=np.zeros(3), inertia=np.zeros((3, 3))))
          add_link(child, len(self.bodies) - 1, np.eye(3), np.zeros(3))

    self.bodies.append(Body('base', -1, np.eye(3), np.zeros(3), np.zeros(3),
                            moment=np.zeros(3), inertia=np.zeros((3, 3))))
    add_link(next(n for n in links if n not in has_parent), 0, np.eye(3),
             np.zeros(3))
    self.joints = self.bodies[1:]
    self.nj = len(self.joints)
    self.nv, self.nq = 6 + self.nj, 7 + self.nj
    self.mass = sum(b.mass for b in self.bodies)
    assert set(self.frames) == set(frames), frames

  def add_frame(self, name, frame, offset):
    """A frame with the axes of another, `offset` away in those."""
    body, rot, pos = self.frames[frame]
    self.frames[name] = (body, rot, pos + rot @ np.asarray(offset))

  @staticmethod
  def _add_inertia(body, inertial, rot, pos):
    mass = float(inertial.find('mass').get('value'))
    tensor = inertial.find('inertia')
    i = {k: float(tensor.get(k, 0)) for k in
         ('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz')}
    local = np.array([[i['ixx'], i['ixy'], i['ixz']],
                      [i['ixy'], i['iyy'], i['iyz']],
                      [i['ixz'], i['iyz'], i['izz']]])
    r, com = _pose(inertial)
    r, com = rot @ r, pos + rot @ com
    body.mass += mass
    body.moment = body.moment + mass * com
    body.inertia = body.inertia + r @ local @ r.T + mass * (
        com @ com * np.eye(3) - np.outer(com, com))

  def _rotations(self, q):
    """Of each body in its parent."""
    out = [None]
    for b, angle in zip(self.joints, ca.vertsplit(q[7:])):
      k = _skew(b.axis)
      turn = (ca.SX(ca.sparsify(ca.DM(np.outer(b.axis, b.axis))))
              + ca.cos(angle) * ca.sparsify(ca.DM(-k @ k))
              + ca.sin(angle) * ca.sparsify(ca.DM(k)))
      out.append(ca.sparsify(ca.DM(b.rot)) @ turn)
    return out

  def inverse_dynamics(self, q, v, a, forces=None):
    """Generalized forces for accelerations `a`, by recursive Newton-Euler.

    `forces` maps a frame to (force, moment) on it, in world axes; the moment is
    about the frame's origin and may be None. The first six entries are what
    would have to push the base, so a legged robot needs them to be zero.
    """
    forces = forces or {}
    rots, base = self._rotations(q), rotation(q[3:7])
    w, dw = [v[3:6]], [a[3:6]]
    # Accelerations of the origins. Gravity acts like accelerating upwards.
    acc = [a[:3] + ca.cross(v[3:6], v[:3]) + base.T @ ca.DM([0, 0, G])]
    to_body = [base.T]
    for i, b in enumerate(self.joints, 1):
      p, r, pos = b.parent, rots[i].T, ca.DM(b.pos)
      acc.append(r @ (acc[p] + ca.cross(dw[p], pos)
                      + ca.cross(w[p], ca.cross(w[p], pos))))
      up, rate = r @ w[p], ca.DM(b.axis) * v[5 + i]
      dw.append(r @ dw[p] + ca.DM(b.axis) * a[5 + i] + ca.cross(up, rate))
      w.append(up + rate)
      to_body.append(r @ to_body[p])
    f, m = [], []
    for i, b in enumerate(self.bodies):
      h, inertia = ca.DM(b.moment), ca.DM(b.inertia)
      f.append(b.mass * acc[i] + ca.cross(dw[i], h)
               + ca.cross(w[i], ca.cross(w[i], h)))
      m.append(inertia @ dw[i] + ca.cross(w[i], inertia @ w[i])
               + ca.cross(h, acc[i]))
    for name, (force, moment) in forces.items():
      i, _, pos = self.frames[name]
      local = to_body[i] @ force
      f[i] -= local
      m[i] -= ca.cross(ca.DM(pos), local)
      if moment is not None:
        m[i] -= to_body[i] @ moment
    tau = [None] * self.nj
    for i in reversed(range(1, len(self.bodies))):
      b = self.bodies[i]
      tau[i - 1] = ca.dot(ca.DM(b.axis), m[i])
      up = rots[i] @ f[i]
      f[b.parent] += up
      m[b.parent] += rots[i] @ m[i] + ca.cross(ca.DM(b.pos), up)
    return ca.vertcat(f[0], m[0], *tau)

  def frame_positions(self, q):
    """World positions of all frames."""
    rots, base = self._rotations(q), rotation(q[3:7])
    out = {}
    for name, (i, _, pos) in self.frames.items():
      point = ca.DM(pos)
      while i:
        point = ca.DM(self.bodies[i].pos) + rots[i] @ point
        i = self.bodies[i].parent
      out[name] = q[:3] + base @ point
    return out

  def frame_velocities(self, q, v):
    """(linear, angular) velocity of all frames in the axes of their body.

    Leaves out the base's rotation: velocities are zero in every frame at once.
    """
    rots = self._rotations(q)
    linear, w = [v[:3]], [v[3:6]]
    for i, b in enumerate(self.joints, 1):
      p, r = b.parent, rots[i].T
      linear.append(r @ (linear[p] + ca.cross(w[p], ca.DM(b.pos))))
      w.append(r @ w[p] + ca.DM(b.axis) * v[5 + i])
    return {name: (linear[i] + ca.cross(w[i], ca.DM(pos)), w[i])
            for name, (i, _, pos) in self.frames.items()}

  def frame_axes(self, q, name):
    """World rotation of a frame."""
    i, rot, _ = self.frames[name]
    rots, out = self._rotations(q), ca.DM(rot)
    while i:
      out, i = rots[i] @ out, self.bodies[i].parent
    return rotation(q[3:7]) @ out

  def frame_poses(self, joints, base=None):
    """(rotation, position) of all frames, in the base or, if its rotation and
    position are given, in the world."""
    rots = self._rotations(ca.vertcat(ca.DM.zeros(7), joints))
    poses = [base or (ca.DM.eye(3), ca.DM.zeros(3))]
    for i, b in enumerate(self.joints, 1):
      rot, pos = poses[b.parent]
      poses.append((rot @ rots[i], pos + rot @ ca.DM(b.pos)))
    return {name: (poses[i][0] @ ca.sparsify(ca.DM(rot)),
                   poses[i][1] + poses[i][0] @ ca.DM(pos))
            for name, (i, rot, pos) in self.frames.items()}

  def integrate(self, q, step):
    """q (+) step, where the base moves by step[:3] in its mean axes."""
    half = quat_product(q[3:7], quat_exp(step[3:6] / 2))
    return ca.vertcat(q[:3] + rotation(half) @ step[:3],
                      quat_product(q[3:7], quat_exp(step[3:6])),
                      q[7:] + step[6:])


# Every robot the problems use. Angles of locked joints are Pinocchio's zero.


def go2(frames=('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot')):
  return Robot('go2_description/urdf/go2.urdf', frames)


def anymal():
  return Robot('anymal_b_simple_description/robots/anymal.urdf',
               ('LF_FOOT', 'RF_FOOT', 'LH_FOOT', 'RH_FOOT'))


G1_LOCKED = {f'{side}_wrist_{axis}_joint': 0.0
             for side in ('left', 'right') for axis in ('roll', 'pitch', 'yaw')}


def g1(frames=('left_ankle_roll_link', 'right_ankle_roll_link')):
  """A 29-joint humanoid with its six wrist joints locked."""
  return Robot('g1_description/urdf/g1_29dof_rev_1_0.urdf', frames, G1_LOCKED)


# Arms. Their base is the link that the URDF starts from, so a bolted arm is one
# whose base neither turns nor moves.


def panda(frames=('panda_hand_tcp',)):
  """Seven joints. The fingers are locked at zero, which is closed."""
  return Robot('panda_description/urdf/panda.urdf', frames, {
      'panda_finger_joint1': 0.0, 'panda_finger_joint2': 0.0})


def ur5(frames=('tool0',)):
  return Robot('ur_description/urdf/ur5_robot.urdf', frames)


def ur10(frames=('tool0',)):
  return Robot('ur_description/urdf/ur10_robot.urdf', frames)


def solo12(frames=('FL_FOOT', 'FR_FOOT', 'HL_FOOT', 'HR_FOOT')):
  return Robot('solo_description/robots/solo12.urdf', frames)


ROBOTS = {
    'go2_description/urdf/go2.urdf': go2,
    'anymal_b_simple_description/robots/anymal.urdf': anymal,
    'g1_description/urdf/g1_29dof_rev_1_0.urdf': g1,
    'panda_description/urdf/panda.urdf': panda,
    'ur_description/urdf/ur5_robot.urdf': ur5,
    'ur_description/urdf/ur10_robot.urdf': ur10,
    'solo_description/robots/solo12.urdf': solo12,
}
