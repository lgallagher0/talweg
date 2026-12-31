#!/usr/bin/env python3
"""Checks capsules.py against Coal and Pinocchio, at random points.

  distances     Two random capsules, also parallel, crossing and point-like.
  robots        All pairs of a robot, at random postures: our kinematics and
                distances against Pinocchio's and Coal's.
  enclosure     Points on the meshes, by how far they stick out of the capsules.
                Capsules are convex and pieces of a mesh are cut by planes, so
                corners would do. Random points test the cutting.
  derivatives   Gradient and Hessian against differences, away from kinks.

Fails above 1e-7, which is what Coal's own distance is good for, or if a mesh
sticks out by more than 1e-6 m.
"""

import pathlib
import sys

VENV = pathlib.Path.home() / '.cache/talweg/venv/bin/python'
if sys.prefix == sys.base_prefix and VENV.exists():
  import os
  os.execv(VENV, [str(VENV), __file__, *sys.argv[1:]])

# pylint: disable=wrong-import-position
import casadi as ca
import coal
import numpy as np
import pinocchio as pin

import capsules
import rigid_body


def coal_capsule(start, end, radius):
  """Geometry and pose of a capsule between two points."""
  start, end = np.asarray(start, float), np.asarray(end, float)
  axis, length = end - start, np.linalg.norm(end - start)
  if length == 0:
    return coal.Sphere(radius), coal.Transform3s(np.eye(3), start)
  turn = pin.Quaternion.FromTwoVectors(np.array([0, 0, 1.0]), axis / length)
  return coal.Capsule(radius, length), coal.Transform3s(
      turn.toRotationMatrix(), (start + end) / 2)


def coal_distance(first, second):
  request, result = coal.DistanceRequest(), coal.DistanceResult()
  request.enable_signed_distance = True
  return coal.distance(*first, *second, request, result)


def ours(first, second):
  """The clearance of two (start, end, radius), and the distance from it."""
  a, b = (capsules.Capsule('', tuple(c[0]), tuple(c[1]), c[2])
          for c in (first, second))
  value = float(ca.DM(capsules.clearance(a, capsules.ends(a, {}), b,
                                         capsules.ends(b, {}))))
  reach = a.radius + b.radius
  return value, np.sqrt(max(0.0, 2 * reach * value + reach**2)) - reach


def check_distances(random, trials=4000):
  worst, deep = 0.0, 0
  for trial in range(trials):
    pair = []
    for _ in range(2):
      start = random.uniform(-0.5, 0.5, 3)
      pair.append([start, start + random.uniform(-0.6, 0.6, 3),
                   random.uniform(0.02, 0.15)])
    kind = trial % 5
    if kind == 1:  # Parallel, or nearly so.
      pair[1][1] = pair[1][0] + random.uniform(-2, 2) * (
          pair[0][1] - pair[0][0]) + random.choice([0, 1e-9, 1e-5]) * (
              random.normal(size=3))
    if kind == 2:  # Points.
      pair[trial % 2][1] = pair[trial % 2][0]
    if kind == 3:
      for c in pair:
        c[1] = c[0]
    if kind == 4:  # Along one line.
      pair[1][0] = pair[0][0] + 1.7 * (pair[0][1] - pair[0][0])
      pair[1][1] = pair[0][0] + 3.0 * (pair[0][1] - pair[0][0])
    value, distance = ours(*pair)
    theirs = coal_distance(*(coal_capsule(*c) for c in pair))
    deep += theirs < 0
    if theirs > -0.9 * (pair[0][2] + pair[1][2]):  # Axes that nearly cross.
      worst = max(worst, abs(distance - theirs))
    assert abs(theirs) < 1e-7 or (value > 0) == (theirs > 0)
  print(f'  distances    {worst:.1e}   ({trials} pairs, {deep} overlapping)')
  return worst < 1e-7


def check_derivatives(random, trials=300):
  x, reach = ca.SX.sym('x', 12), 0.1
  a, b = x[:3], x[3:6]
  f = capsules._clearance_function(False, False)(a, x[6:9], b, x[9:], reach)
  slope = ca.gradient(f, x)
  g = ca.Function('g', [x], [slope])
  h = ca.Function('h', [x], [ca.jacobian(slope, x)])
  f = ca.Function('f', [x], [f])
  errors = []
  for _ in range(trials):
    at, d = random.uniform(-0.5, 0.5, 12), random.normal(size=12)
    e = 1e-6
    first = float(f(at + e * d) - f(at - e * d)) / (2 * e)
    second = np.asarray(g(at + e * d) - g(at - e * d)).ravel() / (2 * e)
    image = np.asarray(h(at) @ d).ravel()
    errors.append((abs(first - float(ca.dot(g(at), d))) / (1 + abs(first)),
                   np.max(np.abs(second - image)) / (1 + np.max(np.abs(image)))))
  # A few of the points are within the step of a kink.
  first, second = np.quantile(np.array(errors), 0.97, axis=0)
  print(f'  derivatives  {first:.1e}, second {second:.1e}   (97% of {trials})')
  return first < 1e-7 and second < 1e-6


def check_robot(name, random, trials=100):
  path = capsules.ROBOTS[name][0]
  model, parts = capsules.robot_model(name), capsules.robot_capsules(name)
  pairs = capsules.robot_pairs(name)
  reference = pin.buildModelFromUrdf(str(rigid_body.robot_file(path)))
  moving = [b.name for b in model.joints]
  reference = pin.buildReducedModel(
      reference, [i for i in range(1, reference.njoints)
                  if reference.names[i] not in moving], pin.neutral(reference))
  assert list(reference.names)[1:] == moving
  data = reference.createData()
  q = ca.SX.sym('q', model.nj)
  poses = model.frame_poses(q)
  at = {n: capsules.ends(c, poses) for n, c in parts.items()}
  f = ca.Function('f', [q], [ca.vertcat(*(capsules.clearance(
      parts[a], at[a], parts[b], at[b]) for a, b in pairs))])
  low, high = (np.array([getattr(b, k) for b in model.joints])
               for k in ('lower', 'upper'))
  worst = 0.0
  for _ in range(trials):
    qn = random.uniform(low, high)
    values = np.asarray(f(qn)).ravel()
    pin.framesForwardKinematics(reference, data, qn)
    shapes = {}
    for n, c in parts.items():
      pose = data.oMf[reference.getFrameId(c.link, pin.FrameType.BODY)]
      shapes[n] = coal_capsule(pose.act(np.array(c.start)),
                               pose.act(np.array(c.end)), c.radius)
    for (a, b), value in zip(pairs, values):
      theirs = coal_distance(shapes[a], shapes[b])
      reach = parts[a].radius + parts[b].radius
      if theirs > -0.9 * reach:
        worst = max(worst, abs(np.sqrt(max(
            0.0, 2 * reach * value + reach**2)) - reach - theirs))
  # Enclosure, in the axes of the first link of each part.
  out, points_tried = -np.inf, 0
  for part_name, part in capsules.ROBOTS[name][1].items():
    faces = capsules.triangles(name, part)
    own = [c for n, c in parts.items()
           if n == part_name or n.rsplit('_', 1)[0] == part_name and part.cuts]
    assert len(own) == len(part.cuts) + 1
    which = random.integers(len(faces), size=3000)
    weights = random.dirichlet(np.ones(3), 3000)
    points = np.vstack([faces.reshape(-1, 3),
                        np.einsum('ij,ijk->ik', weights, faces[which])])
    outside = np.min([capsules.distance_to_segment(points, c.start, c.end)
                      - c.radius for c in own], axis=0)
    # Coal's word for the ones closest to the surface.
    for i in np.argsort(outside)[-20:]:
      tiny = coal.Sphere(1e-9), coal.Transform3s(np.eye(3), points[i])
      outside[i] = min(coal_distance(tiny, coal_capsule(c.start, c.end, c.radius))
                       for c in own)
    out, points_tried = max(out, outside.max()), points_tried + len(points)
  print(f'  {name:<6} {len(pairs):>4} pairs, distances {worst:.1e}, meshes stick '
        f'out by {max(0.0, out):.1e} ({points_tried} points)')
  return worst < 1e-7 and out < 1e-6


if __name__ == '__main__':
  rng = np.random.default_rng(1)
  sys.exit(not all([check_distances(rng), check_derivatives(rng), *(
      check_robot(robot, rng) for robot in capsules.ROBOTS)]))
