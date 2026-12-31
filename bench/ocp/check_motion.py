"""Distances along a finished motion, by Pinocchio and Coal alone.

The problems constrain a selection of pairs, at the nodes. This looks at every
pair of a robot that can be apart, every obstacle and other arm, and halfway
between nodes too. bench/hard.py calls it for each solved collision problem.

Left out are pairs of neighbours, such as a trunk and its thighs, whose capsules
are within 2 mm of each other when the robot just stands: there the capsules are
too thick to say anything.
"""

import functools

import numpy as np
import pinocchio as pin

import capsules
import rigid_body
from check_capsules import coal_capsule, coal_distance
from problems import collision


class Motion:

  def __init__(self, name):
    self.scene = scene = collision.SCENES[name]()
    self.robot = scene.robot_name
    path = capsules.ROBOTS[self.robot][0]
    self.arms = isinstance(scene, collision.Arms)
    file = str(rigid_body.robot_file(path))
    full = (pin.buildModelFromUrdf(file) if self.arms else
            pin.buildModelFromUrdf(file, pin.JointModelFreeFlyer()))
    joints = capsules.robot_model(self.robot).joints
    moving = [b.name for b in joints]
    keep = {'universe', 'root_joint', *moving}
    self.model = pin.buildReducedModel(
        full, [i for i in range(1, full.njoints) if full.names[i] not in keep],
        pin.neutral(full))
    assert list(self.model.names)[-len(moving):] == moving
    self.data = self.model.createData()
    self.parts = capsules.robot_capsules(self.robot)
    own = capsules.robot_pairs(self.robot)
    copies = len(scene.mounts) if self.arms else 1
    self.obstacles = ([scene.parts[i] for i in scene.obstacles] if self.arms
                      else list(scene.obstacles))
    pairs = {((i, a), (i, b)) for i in range(copies) for a, b in own}
    if self.arms:
      names = [*scene.names, *range(len(self.obstacles))]
      chosen = {(names[a], names[b]) for a, b in scene.pairs}
      # The first link is part of the base.
      fixed = {n for n, c in self.parts.items()
               if self.model.frames[self.model.getFrameId(
                   c.link, pin.FrameType.BODY)].parentJoint == 0}
      pairs |= {((0, a), (1, b)) for a in self.parts for b in self.parts
                if copies == 2 and not (a in fixed and b in fixed)}
    else:
      name = lambda n: n if isinstance(n, int) else (0, n)
      chosen, fixed = {(name(a), name(b)) for a, b in scene.named}, set()
    pairs |= {((i, n), o) for i in range(copies) for n in self.parts
              if n not in fixed for o in range(len(self.obstacles))}
    self.pairs = sorted(pairs, key=str)
    if not self.arms:
      near = self.distances(scene.legged.stand) < 2e-3
      self.pairs = [p for p, n in zip(self.pairs, near)
                    if not n or p in chosen or p[::-1] in chosen]
    flip = {(b, a) for a, b in chosen}
    self.chosen = [p in chosen or p in flip for p in self.pairs]
    assert sum(self.chosen) == len(chosen), 'a constrained pair is missing'

  def distances(self, q):
    shapes, copies = {}, len(self.scene.mounts) if self.arms else 1
    for i in range(copies):
      own = q[i * self.model.nq:(i + 1) * self.model.nq]
      pin.framesForwardKinematics(self.model, self.data, own)
      base = pin.SE3.Identity()
      if self.arms:
        turn, at = self.scene.mounts[i].pose
        base = pin.SE3(np.asarray(turn.full()), np.asarray(at).ravel())
      for n, c in self.parts.items():
        pose = base * self.data.oMf[
            self.model.getFrameId(c.link, pin.FrameType.BODY)]
        shapes[i, n] = coal_capsule(pose.act(np.array(c.start)),
                                    pose.act(np.array(c.end)), c.radius)
    for o, c in enumerate(self.obstacles):
      shapes[o] = coal_capsule(c.start, c.end, c.radius)
    return np.array([coal_distance(shapes[a], shapes[b])
                     for a, b in self.pairs])

  def check(self, states, dt):
    """The least distance of the constrained pairs at nodes, of the same between
    nodes, and of all others at either. The given first state is left out."""
    nq = self.model.nq * (len(self.scene.mounts) if self.arms else 1)
    q, v = states[:, :nq], states[:, nq:]
    middle = []
    for k in range(len(q) - 1):
      if self.arms:  # Exact, since accelerations are held.
        middle.append((q[k] + q[k + 1]) / 2 + dt / 8 * (v[k] - v[k + 1]))
      else:
        a, b = q[k].copy(), q[k + 1].copy()
        a[3:7] /= np.linalg.norm(a[3:7])
        b[3:7] /= np.linalg.norm(b[3:7])
        middle.append(pin.interpolate(self.model, a, b, 0.5))
    nodes = np.array([self.distances(a) for a in q[1:]])
    between = np.array([self.distances(a) for a in middle])
    chosen = np.array(self.chosen)
    others = np.vstack([nodes, between])[:, ~chosen]
    worst = np.unravel_index(np.argmin(others), others.shape)[1]
    return dict(nodes=nodes[:, chosen].min(), between=between[:, chosen].min(),
                others=others.min(),
                other_pair=str([p for p, c in zip(self.pairs, self.chosen)
                                if not c][worst]))


@functools.lru_cache(None)
def motion(name):
  return Motion(name)
