"""Robots as capsules, and the exact distance between two capsules.

A capsule is every point within `radius` of a segment; a sphere is a capsule
whose segment is a point. capsules.json holds those of every robot, fitted to
its meshes, and the pairs of them that can touch, made by

  ~/.cache/talweg/venv/bin/python bench/ocp/capsules.py [--pairs] [robot...]

which with --pairs only chooses the pairs again (see choose_pairs).
check_capsules.py confirms with Coal that they enclose the meshes, and that the
distances here are right.

The distance is the exact one, and nothing is smoothed. Its second derivatives
jump where a closest point reaches the end of a segment. For parallel segments the
closest points are not unique, and its gradient jumps too.
"""

import dataclasses
import functools
import json
import pathlib
import sys
import xml.etree.ElementTree as ET

import casadi as ca
import numpy as np

import rigid_body as rb

FILE = pathlib.Path(__file__).resolve().parent / 'capsules.json'


# Distances.


def closest_squared(a, da, b, db):
  """Squared distance between the segments a + s da and b + t db, s and t in
  [0, 1]. A direction of None makes a segment a point."""
  if da is None and db is None:
    return ca.sumsqr(a - b)
  clamp = lambda s: ca.fmin(1, ca.fmax(0, s))
  if da is None:
    a, da, b, db = b, db, a, da
  r = a - b
  if db is None:
    return ca.sumsqr(r + clamp(-ca.dot(r, da) / ca.sumsqr(da)) * da)
  # Minimize over s and t, then clamp one and minimize over the other again. See
  # C. Ericson, Real-Time Collision Detection, 5.1.9.
  aa, bb, ab = ca.sumsqr(da), ca.sumsqr(db), ca.dot(da, db)
  ar, br = ca.dot(da, r), ca.dot(db, r)
  det = aa * bb - ab**2
  parallel = det < 1e-12 * aa * bb
  s = ca.if_else(parallel, 0, clamp(
      (ab * br - ar * bb) / ca.if_else(parallel, 1, det)))
  t = (ab * s + br) / bb
  s = ca.if_else(t < 0, clamp(-ar / aa),
                 ca.if_else(t > 1, clamp((ab - ar) / aa), s))
  return ca.sumsqr(r + s * da - clamp(t) * db)


@functools.lru_cache(None)
def _clearance_function(first_is_point, second_is_point):
  a, da, b, db = (ca.SX.sym(n, 3) for n in ('a', 'da', 'b', 'db'))
  reach = ca.SX.sym('reach')
  squared = closest_squared(a, None if first_is_point else da, b,
                            None if second_is_point else db)
  return ca.Function('clearance', [a, da, b, db, reach],
                     [(squared - reach**2) / (2 * reach)], {'cse': True})


@dataclasses.dataclass(frozen=True)
class Capsule:
  """In the axes of a link, or of the world if `link` is empty."""
  link: str
  start: tuple
  end: tuple
  radius: float

  @property
  def is_point(self):
    return self.start == self.end


def clearance(first, ends1, second, ends2):
  """Positive if two capsules are apart, in metres.

  Equals d + d^2 / (2 R) for a distance d and the sum R of the radii: zero, and
  with the slope of the distance, exactly where they touch. Unlike the distance
  it has a gradient everywhere but at kinks, though it is zero where the axes
  cross.
  """
  a, b = ends1[0], ends2[0]
  f = _clearance_function(first.is_point, second.is_point)
  return f(a, ends1[1] - a, b, ends2[1] - b, first.radius + second.radius)


def ends(capsule, poses):
  """World positions of a capsule's end points. `poses` maps links to (rotation,
  position)."""
  if not capsule.link:
    return ca.DM(capsule.start), ca.DM(capsule.end)
  rot, pos = poses[capsule.link]
  return tuple(pos + rot @ ca.DM(p) for p in (capsule.start, capsule.end))


class Separation:
  """One constraint per pair of capsules, positive if they are apart, for
  model.StageKind.more.

  `points(x)` gives the end points of all capsules, one after the other, as a
  column. Each pair only sees twelve numbers of them, so derivatives go through
  the points. Written out in terms of the state they would be megabytes of code.
  """

  def __init__(self, num_states, parts, points, pairs):
    """`parts` are capsules, `pairs` positions in it."""
    self.size = len(pairs)
    x = ca.SX.sym('x', num_states)
    at = ca.densify(points(x))
    assert at.numel() == 6 * len(parts)
    pull = ca.SX.sym('pull', at.numel())
    options = {'cse': True}
    self._points = ca.Function('points', [x], [at, ca.jacobian(at, x)], options)
    self._bend = ca.Function('bend', [x, pull], [
        ca.hessian(ca.dot(pull, at), x)[0]], options)
    self._pairs = []
    for i, j in pairs:
      a, b = parts[i], parts[j]
      rows = [*range(6 * i, 6 * i + 6), *range(6 * j, 6 * j + 6)]
      self._pairs.append((_pair_function(a.is_point, b.is_point),
                          a.radius + b.radius, rows))

  def values(self, x):
    at = self._points(x)[0]
    return ca.vertcat(*(f(at[rows], reach)[0] for f, reach, rows in self._pairs))

  def jacobian(self, x):
    at, slope = self._points(x)
    return ca.vertcat(*(f(at[rows], reach)[1].T @ slope[rows, :]
                        for f, reach, rows in self._pairs))

  def hessian(self, x, weights):
    at, slope = self._points(x)
    pull, out = ca.MX.zeros(at.numel()), 0
    for i, (f, reach, rows) in enumerate(self._pairs):
      _, gradient, curvature = f(at[rows], reach)
      pull[rows] += weights[i] * gradient
      part = slope[rows, :]
      out += part.T @ (weights[i] * curvature) @ part
    return out + self._bend(x, pull)


class Guarded:
  """A Separation that also holds between nodes, for StageKind.more.

  The end points of every capsule in a pair move at no more than `speed`, and so
  does each point between them. From the nearer node, a distance to something at
  rest can then shrink by speed * dt / 2 at most, and one between two moving
  bodies by twice that. `margins`, one per pair, are what is kept at the nodes.

  Speeds are limited at nodes. Joint rates are linear in time between two nodes,
  so what is neglected is only how the Jacobian changes within a step.
  """

  def __init__(self, separation, num_states, parts, points, rate, pairs, speed,
               margins):
    """`rate(x)` is dx/dt, where only what `points` depends on matters."""
    self._separation = separation
    x = ca.SX.sym('x', num_states)
    at = ca.densify(points(x))
    moving = ca.jtimes(at, x, rate(x))
    rows = []
    for i in sorted({i for pair in pairs for i in pair}):
      if parts[i].link:
        rows += [1 - ca.sumsqr(moving[j:j + 3]) / speed**2
                 for j in ((6 * i,) if parts[i].is_point else (6 * i, 6 * i + 3))]
    rows = ca.vertcat(*rows)
    self.size = separation.size + rows.numel()
    # In terms of clearance(): d + d^2 / (2 R).
    self._shift = ca.DM([
        m + m**2 / (2 * (parts[i].radius + parts[j].radius))
        for (i, j), m in zip(pairs, margins)])
    w, options = ca.SX.sym('w', rows.numel()), {'cse': True}
    self._rows = ca.Function('speeds', [x], [rows, ca.jacobian(rows, x)], options)
    self._curve = ca.Function(
        'speeds_bend', [x, w], [ca.hessian(ca.dot(w, rows), x)[0]], options)

  def values(self, x):
    return ca.vertcat(self._separation.values(x) - self._shift, self._rows(x)[0])

  def jacobian(self, x):
    return ca.vertcat(self._separation.jacobian(x), self._rows(x)[1])

  def hessian(self, x, weights):
    count = self._separation.size
    return self._separation.hessian(x, weights[:count]) + self._curve(
        x, weights[count:])


@functools.lru_cache(None)
def _pair_function(first_is_point, second_is_point):
  """Clearance of two segments given by their ends, and its derivatives."""
  z, reach = ca.SX.sym('z', 12), ca.SX.sym('reach')
  value = _clearance_function(first_is_point, second_is_point)(
      z[:3], z[3:6] - z[:3], z[6:9], z[9:] - z[6:9], reach)
  curvature, gradient = ca.hessian(value, z)
  return ca.Function(f'pair{int(first_is_point)}{int(second_is_point)}',
                     [z, reach], [value, ca.densify(gradient),
                                  ca.densify(curvature)], {'cse': True})


# Robots.


@dataclasses.dataclass(frozen=True)
class Part:
  """What one or more capsules enclose: links that move together. They are cut
  by planes at `cuts` along `axis` of the first link, one capsule per piece."""
  links: tuple
  axis: int = 0
  cuts: tuple = ()
  geometry: str = 'collision'  # Which meshes of the URDF.


def _sides(names):
  return {side + n: dataclasses.replace(
      part, links=tuple(side + l for l in part.links))
          for side in ('left_', 'right_') for n, part in names.items()}


ROBOTS = {
    'panda': ('panda_description/urdf/panda.urdf', {
        'link0': Part(('panda_link0',)),
        'link1': Part(('panda_link1',)),
        'link2': Part(('panda_link2',)),
        'link3': Part(('panda_link3',)),
        'link4': Part(('panda_link4',)),
        'link5': Part(('panda_link5',), 2, (-0.12,)),
        'link6': Part(('panda_link6',)),
        'link7': Part(('panda_link7',)),
        'hand': Part(('panda_hand',)),
        'fingers': Part(('panda_leftfinger', 'panda_rightfinger')),
    }),
    'ur5': ('ur_description/urdf/ur5_robot.urdf', {
        'base': Part(('base_link',)),
        'shoulder': Part(('shoulder_link',)),
        'upper_arm': Part(('upper_arm_link',)),
        'forearm': Part(('forearm_link',)),
        'wrist_1': Part(('wrist_1_link',)),
        'wrist_2': Part(('wrist_2_link',)),
        'wrist_3': Part(('wrist_3_link', 'ee_link')),
    }),
    'go2': ('go2_description/urdf/go2.urdf', {
        'base': Part(('base',), 1, (0.0,)),
        **{leg + n: Part(tuple(leg + l for l in links))
           for leg in ('FL_', 'FR_', 'RL_', 'RR_')
           for n, links in (('hip', ('hip',)), ('thigh', ('thigh',)),
                            ('calf', ('calf',)), ('foot', ('foot',)))
           if n != 'hip' or leg[0] == 'R'},
    }),
    'g1': ('g1_description/urdf/g1_29dof_rev_1_0.urdf', {
        'pelvis': Part(('pelvis_contour_link',)),
        'torso': Part(('torso_link',), 1, (0.0,)),
        'head': Part(('head_link',)),
        **_sides({
            'hip': Part(('hip_roll_link',)),
            'thigh': Part(('hip_yaw_link',), 0, (0.0,)),
            'shin': Part(('knee_link',)),
            'foot': Part(('ankle_roll_link',), geometry='visual'),
            'upper_arm': Part(('shoulder_yaw_link',)),
            'forearm': Part(('elbow_link', 'wrist_roll_link')),
            'hand': Part(('wrist_pitch_link', 'wrist_yaw_link', 'rubber_hand'),
                         geometry='visual'),
        }),
    }),
}


@functools.lru_cache(None)
def robot_capsules(robot):
  """{name: Capsule}. A part cut in pieces has names such as torso_0."""
  stored = json.loads(FILE.read_text())[robot]['capsules']
  return {name: Capsule(c['link'], tuple(c['start']), tuple(c['end']),
                        c['radius']) for name, c in stored.items()}


@functools.lru_cache(None)
def robot_pairs(robot):
  """Pairs of names of capsules of one robot that must not touch."""
  return [tuple(p) for p in json.loads(FILE.read_text())[robot]['pairs']]


def robot_model(robot):
  """A rigid_body.Robot that has the links of all capsules as frames."""
  links = {c.link: None for c in robot_capsules(robot).values()}
  return getattr(rb, robot)(tuple(links))


# Pairs. Chosen once, by hand.

SRDF = {'panda': 'panda_description/srdf/panda.srdf',
        'ur5': 'ur_description/srdf/ur5.srdf',
        'go2': 'go2_description/srdf/go2.srdf'}
SAMPLES = 100_000
NEVER = 0.01  # Pairs that always keep this distance are left out.


def candidate_pairs(robot, model):
  """All pairs of links but those disabled in the SRDF. The G1 has none, so there
  it is all but links on the same or on neighbouring moving bodies."""
  capsules, parts = robot_capsules(robot), ROBOTS[robot][1]
  links = {name: set(parts.get(name, parts.get(name.rsplit('_', 1)[0])).links)
           for name in capsules}
  names = list(capsules)
  every = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
           if not links[a] & links[b]]
  if robot in SRDF:
    root = ET.parse(rb.robot_file(SRDF[robot])).getroot()
    disabled = {frozenset((e.get('link1'), e.get('link2')))
                for e in root.findall('disable_collisions')}
    return [(a, b) for a, b in every if any(
        frozenset((i, j)) not in disabled for i in links[a] for j in links[b])]
  body = {name: model.frames[c.link][0] for name, c in capsules.items()}

  def near(a, b):
    a, b = body[a], body[b]
    return a == b or model.bodies[a].parent == b or model.bodies[b].parent == a
  return [(a, b) for a, b in every if not near(a, b)]


def choose_pairs(robot):
  """Candidates that can touch, but do not do so in every posture.

  Tried at random postures within the joint limits. A pair that never comes
  closer than NEVER cannot touch. One that touches in more than 95% of them is a
  joint where our capsules overlap although the links do not.
  """
  model, capsules = robot_model(robot), robot_capsules(robot)
  pairs = candidate_pairs(robot, model)
  q = ca.SX.sym('q', model.nj)
  poses = model.frame_poses(q)
  at = {name: ends(c, poses) for name, c in capsules.items()}
  gaps = ca.Function('gaps', [q], [ca.vertcat(*(
      ca.sqrt(closest_squared(
          at[a][0], None if capsules[a].is_point else at[a][1] - at[a][0],
          at[b][0], None if capsules[b].is_point else at[b][1] - at[b][0]))
      - capsules[a].radius - capsules[b].radius for a, b in pairs))])
  low = np.array([b.lower for b in model.joints])
  high = np.array([b.upper for b in model.joints])
  random = np.random.default_rng(0)
  samples = random.uniform(low, high, (SAMPLES, model.nj)).T
  gaps = np.hstack([np.asarray(gaps(part)) for part in np.array_split(
      samples, SAMPLES // 1000, axis=1)])
  can_touch, touching = gaps.min(axis=1) < NEVER, (gaps < 0).mean(axis=1)
  kept = [p for p, can, often in zip(pairs, can_touch, touching)
          if can and often < 0.95]
  overlapping = [p for p, often in zip(pairs, touching) if often >= 0.95]
  print(f'{robot}: {len(pairs)} candidates, {len(kept)} kept, '
        f'{np.sum(~can_touch)} never touch, overlapping {overlapping}')
  return kept


# Fitting. Runs once, by hand.


def triangles(robot, part):
  """Triangles of a part, (n, 3, 3), in the axes of its first link."""
  import pinocchio as pin  # pylint: disable=import-outside-toplevel
  path = str(rb.robot_file(ROBOTS[robot][0]))
  share = str(rb.robot_file(ROBOTS[robot][0]).parents[4])
  kind = (pin.GeometryType.VISUAL if part.geometry == 'visual'
          else pin.GeometryType.COLLISION)
  model = pin.buildModelFromUrdf(path)
  shapes = pin.buildGeomFromUrdf(model, path, kind, package_dirs=share)
  data = model.createData()
  pin.framesForwardKinematics(model, data, pin.neutral(model))
  home = data.oMf[model.getFrameId(part.links[0], pin.FrameType.BODY)]
  out = []
  for link in part.links:
    frame = model.getFrameId(link, pin.FrameType.BODY)
    for shape in shapes.geometryObjects:
      if shape.parentFrame != frame:
        continue
      pose = home.actInv(data.oMi[shape.parentJoint] * shape.placement)
      points, faces = _mesh(shape)
      points = points * np.asarray(shape.meshScale).ravel()
      out.append((points @ pose.rotation.T + pose.translation)[faces])
  assert out, (robot, part)
  return np.concatenate(out)


def _mesh(shape):
  geometry = shape.geometry
  if hasattr(geometry, 'halfSide'):  # A box.
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1)
                        for z in (-1, 1)]) * np.asarray(geometry.halfSide)
    return corners, np.array([[0, 1, 3], [0, 3, 2], [4, 5, 7], [4, 7, 6],
                              [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                              [0, 2, 6], [0, 6, 4], [1, 3, 7], [1, 7, 5]])
  points = np.asarray(geometry.vertices())
  faces = [geometry.tri_indices(i) for i in range(geometry.num_tris)]
  return points, np.array([[f[0], f[1], f[2]] for f in faces])


def cut(faces, axis, low, high):
  """The parts of triangles between two planes, as points of their corners."""
  out = []
  for corners in faces:
    for bound, sign in ((low, 1), (high, -1)):
      kept = []
      for p, q in zip(corners, np.roll(corners, -1, axis=0)):
        dp, dq = sign * (p[axis] - bound), sign * (q[axis] - bound)
        if dp >= 0:
          kept.append(p)
        if dp * dq < 0:
          kept.append(p + dp / (dp - dq) * (q - p))
      corners = np.array(kept)
      if not kept:
        break
    out.extend(corners)
  return np.array(out)


def distance_to_segment(points, start, end):
  start, axis = np.asarray(start), np.subtract(end, start)
  along = np.clip((points - start) @ axis / max(axis @ axis, 1e-30), 0, 1)
  return np.linalg.norm(points - start - along[:, None] * axis, axis=1)


def fit(points):
  """The smallest capsule around points that we find from a few starts."""
  directions = np.random.default_rng(0).normal(size=(150, 3))
  chosen = set(np.argmax(points @ directions.T, axis=0))
  centre = points.mean(axis=0)
  axes = np.linalg.svd(points - centre, full_matrices=False)[2]
  best = None
  for axis in axes:
    span = (points - centre) @ axis
    start, end = (centre + 0.7 * s * axis for s in (span.min(), span.max()))
    active = set(chosen)
    for _ in range(20):
      start, end = _fit_active(points[sorted(active)], start, end)
      gaps = distance_to_segment(points, start, end)
      inside = gaps[sorted(active)].max()
      if gaps.max() < inside + 1e-6:
        break
      active.add(int(np.argmax(gaps)))
    start, end = np.round(start, 4), np.round(end, 4)
    if np.linalg.norm(end - start) < 2e-3:
      start = end = np.round((start + end) / 2, 4)
    radius = np.ceil(distance_to_segment(points, start, end).max() * 1e4) / 1e4
    volume = radius**2 * (np.linalg.norm(end - start) + 4 / 3 * radius)
    if best is None or volume < best[0]:
      best = volume, start + 0.0, end + 0.0, float(radius)
  return best[1:]


def _fit_active(points, start, end):
  n = len(points)
  a, b, r, t = (ca.SX.sym(*s) for s in (('a', 3), ('b', 3), ('r',), ('t', n)))
  rows = [ca.sumsqr(ca.DM(p) - a - t[i] * (b - a)) - r**2
          for i, p in enumerate(points)]
  volume = r**2 * (ca.sqrt(ca.sumsqr(b - a) + 1e-8) + 4 / 3 * r)
  solver = ca.nlpsol('fit', 'ipopt', {
      'x': ca.vertcat(a, b, r, t), 'f': 1e3 * volume, 'g': ca.vertcat(*rows)}, {
          'print_time': False, 'ipopt.print_level': 0, 'ipopt.sb': 'yes',
          'ipopt.mu_init': 1e-3})
  radius = distance_to_segment(points, start, end).max()
  along = np.clip((points - start) @ (end - start) / max(
      np.sum((end - start)**2), 1e-12), 0.02, 0.98)
  found = solver(x0=[*start, *end, 1.05 * radius, *along], ubg=0,
                 lbx=[-ca.inf] * 6 + [1e-3] + [0] * n,
                 ubx=[ca.inf] * 7 + [1] * n)['x']
  found = np.asarray(found).ravel()
  return found[:3], found[3:6]


def fit_robot(robot):
  out = {}
  for name, part in ROBOTS[robot][1].items():
    faces = triangles(robot, part)
    planes = [-np.inf, *part.cuts, np.inf]
    for i, (low, high) in enumerate(zip(planes, planes[1:])):
      points = cut(faces, part.axis, low, high) if part.cuts else (
          faces.reshape(-1, 3))
      points = np.unique(np.round(points, 7), axis=0)
      start, end, radius = fit(points)
      key = f'{name}_{i}' if part.cuts else name
      out[key] = dict(link=part.links[0], start=list(start), end=list(end),
                      radius=radius)
      size = points.max(axis=0) - points.min(axis=0)
      print(f'{robot:6} {key:18} length {np.linalg.norm(end - start):.3f} '
            f'radius {radius:.4f}  mesh {np.round(size, 3)}', flush=True)
  return out


def save(stored):
  text = []
  for robot, parts in stored.items():
    rows = ',\n'.join(f'  "{k}": {json.dumps(v)}'
                      for k, v in parts['capsules'].items())
    pairs = ',\n'.join('  ' + json.dumps(p) for p in parts['pairs'])
    text.append(f'"{robot}": {{"capsules": {{\n{rows}\n}}, '
                f'"pairs": [\n{pairs}\n]}}')
  FILE.write_text('{\n' + ',\n'.join(text) + '\n}\n')


def main():
  stored = json.loads(FILE.read_text()) if FILE.exists() else {}
  robots = [a for a in sys.argv[1:] if a != '--pairs'] or ROBOTS
  for robot in robots:
    if '--pairs' not in sys.argv:
      stored[robot] = dict(capsules=fit_robot(robot), pairs=[])
      save(stored)  # Pairs need the capsules.
      robot_capsules.cache_clear()
    stored[robot]['pairs'] = choose_pairs(robot)
    save(stored)


if __name__ == '__main__':
  main()
