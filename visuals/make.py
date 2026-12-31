#!/usr/bin/env python3
"""Makes the animations of the README and of the page: solves the problems again,
checks every answer, and records the page.

  python3 visuals/make.py [name...] [--steps solve,models,record] [--video]

Without names it makes all of SCENES. Steps, all by default:

  solve    motions/<name>.json: the motion, forces and iterates of a fresh answer
  models   models/<robot>.json: the robots' meshes, reduced
  record   pictures/<name>.gif, with headless Chrome and ffmpeg. --video also
           writes ~/.cache/slop/visuals/<name>.mp4, for a website

Before the first solve: tools/tw build bench_ocp -p release. To look at the page,
run `python3 -m http.server -d visuals` and open http://localhost:8000.

An answer that the independent checker does not accept at 1e-6, or where a robot
touches something between two nodes, ends the program.

Needs CasADi and Pinocchio, so it restarts itself in ~/.cache/slop/venv.
"""

import argparse
import base64
import dataclasses
import functools
import http.server
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import xml.etree.ElementTree as ET

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = pathlib.Path.home() / '.cache/slop'
VENV = CACHE / 'venv/bin/python'
if sys.prefix == sys.base_prefix and VENV.exists():
  os.execv(VENV, [str(VENV), __file__, *sys.argv[1:]])

# pylint: disable=wrong-import-position
sys.path[:0] = [str(ROOT / 'bench'), str(ROOT / 'bench/ocp')]
import casadi as ca
import numpy as np
import pinocchio as pin

import capsules
import check_motion
import export
import model
import registry
import reintegrate
import rigid_body as rb
from problems import collision, contact, whole_body

PROGRAMS = ROOT / 'build/release/bench'
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
SHARE = str(rb.robot_file('.').parents[1])


# Scenes.


@dataclasses.dataclass
class Scene:
  """A problem, and how to show it."""
  problem: str
  title: str
  captions: tuple  # Under the title: while plans form, and for the answer.
  camera: dict  # Its position and target, in metres.
  extract: object  # (scene, states, controls) -> fields of the JSON file.
  slower: float = 1.0  # Playback, as a multiple of the real duration.
  options: tuple = ('preset=InteriorPoint',)
  note: str = ''  # What is only decoration.
  iterates: int = 0  # How many plans to keep on the way to the answer.
  iterates_seconds: float = 0.0  # How long the recording shows them.

  @property
  def entry(self):
    if self.problem in EXAMPLES:
      made = EXAMPLES[self.problem]()
      return registry.Entry(made.name, made, made.scheme, False,
                            library=made.name)
    return registry.entries()[self.problem]


@functools.lru_cache(None)
def readme_pendulum():
  """examples/pendulum.cc, so that the picture beside it shows the same
  iterations. The benchmark's own pendulum has another scale of the cost and
  another form of the goal."""
  x, u = ca.SX.sym('x', 2), ca.SX.sym('u')
  return swing_up('readme_pendulum', x, u, ca.vertcat(x[1], u - 9.81 * ca.sin(x[0])),
                  goal=[np.pi, 0.0], intervals=50, most=5.0)


@functools.lru_cache(None)
def cart_pole(links):
  """examples/cart_pole.cc."""
  cart, mass, length, n = 1.0, 0.3, CART_POLE_LINK, 1 + links
  x, u = ca.SX.sym('x', 2 * n), ca.SX.sym('u')
  q, v = x[:n], x[n:]
  inertia, force = ca.SX.zeros(n, n), ca.SX.zeros(n)
  inertia[0, 0], force[0] = cart + links * mass, u
  for i in range(1, n):
    moment = (n - i) * mass * length
    inertia[0, i] = inertia[i, 0] = moment * ca.cos(q[i])
    force[0] += moment * ca.sin(q[i]) * v[i]**2
    force[i] = -moment * 9.81 * ca.sin(q[i])
    for j in range(1, n):
      both = (n - max(i, j)) * mass * length**2
      inertia[i, j] = both * ca.cos(q[i] - q[j])
      force[i] -= both * ca.sin(q[i] - q[j]) * v[j]**2
  goal = np.array([0.0] + links * [np.pi] + n * [0.0])
  return swing_up(f'cart_pole_{links}', x, u, ca.vertcat(v, ca.solve(inertia, force)),
                  goal=goal, intervals=80, most=8.0, rail=1.0, turn=True)


def swing_up(name, x, u, rate, goal, intervals, most, rail=None, turn=False):
  """From rest at zero to `goal` in 4 s, with two steps per interval. `most` limits
  the control and `rail` the first state. The guess is rest, or with `turn` a
  straight line to the goal."""
  nx, length, empty = x.numel(), 4.0 / intervals, ca.SX.zeros(0, 1)
  rate = ca.Function('rate', [x, u], [rate])
  step, points = length / 2, [x]
  for _ in range(2):
    start = points[-1]
    a = rate(start, u)
    b = rate(start + step / 2 * a, u)
    c = rate(start + step / 2 * b, u)
    d = rate(start + step * c, u)
    points.append(start + step / 6 * (a + 2 * b + 2 * c + d))
  # The limits of the state also hold between the two steps.
  between = empty if rail is None else points[1][0]
  kinds = [
      model.StageKind('swing', nx, 1, ca.SX.sym('k'), ca.vertcat(x, u),
                      points[-1], np.sqrt(length) * u, None, between),
      model.StageKind('goal', nx, 0, ca.SX.sym('k'), x, None, empty, None, empty)]
  limit = np.full(nx, np.inf)
  limit[0] = rail or np.inf
  most_between = [] if rail is None else [rail]
  stages = model.Stages()
  for k in range(intervals):
    stages.add(0, x_lower=-limit, x_upper=limit, u_lower=-most, u_upper=most,
               c_lower=[-r for r in most_between], c_upper=most_between,
               x_guess=np.multiply(goal, turn * k / intervals), u_guess=0.0)
  stages.add(1, x_lower=goal, x_upper=goal, c_lower=[], c_upper=[],
             x_guess=np.multiply(goal, turn), u_guess=0.0)
  built = model.Built(kinds, [stages.data(kinds, np.zeros(nx))], [rate, None], length)
  return model.Staged(name, 'visuals', lambda: built)


CART_POLE_LINK = 0.5  # Metres.
EXAMPLES = {'readme_pendulum': readme_pendulum,
            'cart_pole_1': lambda: cart_pole(1),
            'cart_pole_2': lambda: cart_pole(2)}


def tidy(array, digits=4):
  return np.round(np.asarray(array, float), digits).tolist()


# Robots as bodies with poses.


# URDF, and joints that only the picture leaves out.
URDFS = {
    'panda': 'panda_description/urdf/panda.urdf',
    'ur5': 'ur_description/urdf/ur5_robot.urdf',
    'g1': 'g1_description/urdf/g1_29dof_rev_1_0.urdf',
    'go2': 'go2_description/urdf/go2.urdf',
    'anymal': 'anymal_b_simple_description/robots/anymal.urdf',
}
ARMS = ('panda', 'ur5')


@functools.lru_cache(None)
def pinocchio_robot(robot):
  """The model with the joints that the problems move, and its visual meshes."""
  path = str(rb.robot_file(URDFS[robot]))
  root = [] if robot in ARMS else [pin.JointModelFreeFlyer()]
  full = pin.buildModelFromUrdf(path, *root)
  shapes = pin.buildGeomFromUrdf(full, path, pin.GeometryType.VISUAL,
                                 package_dirs=SHARE)
  moving = [b.name for b in getattr(rb, robot)(()).joints]
  keep = {'universe', 'root_joint', *moving}
  reduced, shapes = pin.buildReducedModel(
      full, shapes,
      [i for i in range(1, full.njoints) if full.names[i] not in keep],
      pin.neutral(full))
  assert list(reduced.names)[-len(moving):] == moving, robot
  return reduced, shapes


def body_poses(robot, q, base=pin.SE3.Identity()):
  """Positions and quaternions of all joints, the fixed base first."""
  known, _ = pinocchio_robot(robot)
  data = known.createData()
  q = q.copy()
  if robot not in ARMS:
    q[3:7] /= np.linalg.norm(q[3:7])
  pin.forwardKinematics(known, data, q)
  poses = [base * data.oMi[i] for i in range(known.njoints)]
  return [tidy(pin.SE3ToXYZQUAT(p)) for p in poses]


def rods(parts):
  return [dict(start=tidy(c.start), end=tidy(c.end), radius=c.radius)
          for c in parts]


def arms_motion(scene, states, controls):
  """One or two arms among bars."""
  del controls
  motion = check_motion.motion(scene.entry.library)
  arms, n = motion.scene, motion.scene.one
  mounts = []
  for mount in arms.mounts:
    turn, at = mount.pose
    mounts.append(pin.SE3(np.asarray(turn.full()), np.asarray(at).ravel()))
  tool = motion.model.getFrameId(arms.tool)

  def pose(x, _=0):
    return [body_poses(arms.robot_name, x[i * n:(i + 1) * n], m)
            for i, m in enumerate(mounts)]

  def hands(x, _=0):
    out = []
    for i, m in enumerate(mounts):
      pin.framesForwardKinematics(motion.model, motion.data,
                                  x[i * n:(i + 1) * n])
      out.append(tidy(m.act(motion.data.oMf[tool].translation)))
    return out

  def touches(x, _):
    """Which arms are inside something."""
    inside = {p[0][0] for p, d in zip(motion.pairs, motion.distances(
        x[:arms.n])) if d < 0}
    inside |= {p[1][0] for p, d in zip(motion.pairs, motion.distances(
        x[:arms.n])) if d < 0 and isinstance(p[1], tuple)}
    return [int(i in inside) for i in range(len(mounts))]
  return dict(models=[arms.robot_name] * len(mounts),
              frames=[pose(x) for x in states],
              traces=np.swapaxes([hands(x) for x in states], 0, 1).tolist(),
              obstacles=rods(motion.obstacles)), dict(
                  pose=pose, hands=hands, touches=touches)


def shelf_motion(scene, states, controls):
  fields, tools = arms_motion(scene, states, controls)
  # They stand behind the bars, far from the arm.
  fields['posts'] = rods([capsules.Capsule('', (x, 0.4, 0), (x, 0.4, 0.93), 0.008)
                          for x in (0.54, 0.68)])
  fields['marks'] = ends(fields['traces'][0])
  return fields, tools


def shape(body, kind, color, **size):
  """A part of a robot without meshes."""
  return dict(body=body, kind=kind, color=color, **size)


def ends(path):
  return [dict(at=path[0], text='start'), dict(at=path[-1], text='goal')]


def quadrotor_motion(scene, states, controls):
  del scene, controls
  up = np.array([0, 0, 1.25])  # The problem has no ground.
  problem = whole_body.Quadrotor([], [0] * 13)
  arm, rotor = problem.arm, 0.075
  parts = [shape(0, 'box', '#26323f', at=[0, 0, 0], size=[0.12, 0.08, 0.05])]
  for i, (x, y) in enumerate(((arm, 0), (0, arm), (-arm, 0), (0, -arm))):
    parts += [
        shape(0, 'rod', '#26323f', start=[0, 0, 0], end=[x, y, 0], radius=0.01),
        shape(0, 'disc', '#8c98a5' if i else '#e07a10',  # The front one.
              at=[x, y, 0.03], radius=rotor)]
  balls = [(np.array(c), r) for c, r in whole_body.SPHERES]
  gap = lambda p: min(np.linalg.norm(p - c) - r for c, r in balls)

  def pose(x, _):
    return [[tidy([*(x[:3] + up), *(x[3:7] / np.linalg.norm(x[3:7]))])]]
  path = [tidy(x[:3] + up) for x in states]
  least = min(gap((1 - w) * a[:3] + w * b[:3])
              for a, b in zip(states, states[1:]) for w in np.linspace(0, 1, 9))
  print(f'  from the centre to a sphere at least {1e3 * least:.0f} mm')
  if least < arm + rotor:
    sys.exit('a rotor touches a sphere')
  return dict(
      models=[dict(bodies=1, shapes=parts)], traces=[path], marks=ends(path),
      frames=[pose(x, 0) for x in states],
      spheres=[dict(at=tidy(c + up), radius=r) for c, r in balls], ghosts=10), dict(
          pose=pose, hands=lambda x, _: [tidy(x[:3] + up)],
          # The problem keeps this distance.
          touches=lambda x, _: [int(gap(x[:3]) < problem.radius - 1e-3)])


def hopper_motion(scene, states, controls):
  """A body on a leg that changes its length, and the force on its foot."""
  del scene
  longest = max(x[3] for x in states)
  print(f'  leg from {min(x[3] for x in states):.2f} to {longest:.2f} m')
  parts = [
      shape(0, 'box', '#5f7f9f', at=[0, 0, 0.03], size=[0.26, 0.16, 0.14]),
      shape(0, 'rod', '#26323f', start=[0, 0, 0], end=[0, 0, -0.18], radius=0.026),
      shape(1, 'rod', '#8c98a5', start=[0, 0, longest - 0.15], end=[0, 0, 0.02], radius=0.014),
      shape(1, 'ball', '#26323f', at=[0, 0, 0.02], radius=0.02)]
  foot = lambda x: [x[0] + x[3] * np.sin(x[2]), 0, x[1] - x[3] * np.cos(x[2])]

  def pose(x):
    turn = [0, np.sin(-x[2] / 2), 0, np.cos(x[2] / 2)]
    return [[tidy([x[0], 0, x[1], *turn]), tidy([*foot(x), *turn])]]
  weight = 3.3 * 9.81
  forces = [[dict(foot=0, at=tidy(foot(x)),
                  force=tidy([10 * (u[3] - u[4]) / weight, 0, 10 * u[2] / weight]))]
            for x, u in zip(states[:-1], controls)]
  return dict(models=[dict(bodies=2, shapes=parts)], frames=[pose(x) for x in states],
              traces=[[tidy(foot(x)) for x in states]], forces=forces), {}


def pendulum_motion(scene, states, controls):
  """Moves along a line, so that time runs to the right."""
  del scene, controls
  step = 3.0 / (len(states) - 1)
  parts = [shape(0, 'rod', '#5f7f9f', start=[0, 0, 0], end=[0, 0, -1], radius=0.016),
           shape(0, 'ball', '#26323f', at=[0, 0, -1], radius=0.07),
           shape(0, 'ball', '#26323f', at=[0, 0, 0], radius=0.03)]
  pivot = lambda k: [k * step, 0, 1.25]
  tip = lambda x, k: tidy(np.array(pivot(k)) - [0, np.sin(x[0]), np.cos(x[0])])
  pose = lambda x, k: [[tidy([*pivot(k), np.sin(-x[0] / 2), 0, 0,
                              np.cos(x[0] / 2)])]]
  axis = capsules.Capsule('', tuple(pivot(0)), tuple(pivot(len(states) - 1)), 0.008)
  path = [tip(x, k) for k, x in enumerate(states)]
  return dict(models=[dict(bodies=1, shapes=parts)], posts=rods([axis]),
              frames=[pose(x, k) for k, x in enumerate(states)], traces=[path],
              ghosts=11), dict(
                  pose=pose, hands=lambda x, k: [tip(x, k)],
                  touches=lambda *_: [0])


def cart_pole_motion(scene, states, controls):
  """A cart on a rail between two stops. The links swing in front of it."""
  del scene, controls
  links, high, front = len(states[0]) // 2 - 1, 1.25, -0.11
  width, link = 0.26, [0, 0, -CART_POLE_LINK]
  parts = [shape(0, 'box', '#5f7f9f', at=[0, 0, 0], size=[width, 0.14, 0.1]),
           shape(0, 'rod', '#26323f', start=[0, 0, 0], end=[0, front, 0], radius=0.022)]
  for i in range(1, 1 + links):
    parts += [shape(i, 'rod', '#e07a10' if i == 1 else '#8c98a5', start=[0, 0, 0],
                    end=link, radius=0.014),
              shape(i, 'ball', '#26323f', at=link, radius=0.045)]

  def joints(x):
    """The cart's joint and the ends of the links."""
    points = [np.array([x[0], front, high])]
    for angle in x[1:1 + links]:
      points.append(points[-1] + CART_POLE_LINK * np.array(
          [np.sin(angle), 0, -np.cos(angle)]))
    return points

  def pose(x, _=0):
    return [[tidy([x[0], 0, high, 0, 0, 0, 1])] + [
        tidy([*p, 0, np.sin(-a / 2), 0, np.cos(a / 2)])
        for p, a in zip(joints(x), x[1:1 + links])]]
  tip = lambda x, _=0: tidy(joints(x)[-1])
  end = 1.0 + width / 2  # Where the side of the cart is at the limit.
  bar = capsules.Capsule('', (-end, 0, high), (end, 0, high), 0.015)
  stops = [capsules.Capsule('', (s * (end + 0.02), 0, high - 0.08),
                            (s * (end + 0.02), 0, high + 0.08), 0.02) for s in (-1, 1)]
  return dict(models=[dict(bodies=1 + links, shapes=parts)], posts=rods([bar, *stops]),
              frames=[pose(x) for x in states], traces=[[tip(x) for x in states]],
              ghosts=11), dict(pose=pose, hands=lambda x, _: [tip(x)],
                               touches=lambda *_: [0])


def legged_motion(scene, states, controls):
  """A legged robot, and the forces of the ground on its feet."""
  name = scene.entry.library
  robot = name.split('_')[0]
  legged = getattr(whole_body, robot)()
  # The feet that push are in the name of each stage.
  built = reintegrate._BUILT[scene.entry.problem.name][0]  # pylint: disable=protected-access
  kinds = built.instances[0]['stage_kind']
  forces = []
  for k, x in enumerate(states[:-1]):
    word = built.kinds[kinds[k]].name.split('_')[0].removeprefix('push')
    stance = [int(c) for c in word]
    feet = np.asarray(legged.foot_points(x[:legged.nq]))
    _, scaled = legged.split_forces(controls[k], stance)
    forces.append([dict(foot=i, at=tidy(feet[:, i]),
                        force=tidy(np.asarray(f[:3]).ravel()))
                   for i, f in scaled.items()])
  return dict(models=[robot],
              frames=[[body_poses(robot, x[:legged.nq])] for x in states],
              # Of the feet that are nearer: both of G1, two of a quadruped.
              traces=np.moveaxis([
                  tidy(legged.foot_points(x[:legged.nq]))
                  for x in states], 2, 0)[0 if robot == 'g1' else 1::2].tolist(),
              # The legs of G1 would hide them.
              forces=forces, forces_on_top=robot == 'g1'), {}


SCENES = {
    'arm_shelf': Scene(
        'arm_shelf_safe@1', 'Reaching into a shelf',
        ('The initial path crosses a shelf bar.',
         'The gripper moves outward to clear the bar.'),
        dict(position=[0.09, -2.3, 1.06], target=[-0.11, 0.0, 0.66]),
        shelf_motion, iterates=60, iterates_seconds=3.0,
        note='Only the horizontal bars constrain the arm.'),
    'go2_jump': Scene(
        'go2_jump', 'Go2 long jump', ('', 'Arrows show the ground reaction force at each foot.'),
        dict(position=[0.65, -1.3, 0.46], target=[0.12, 0.0, 0.25]),
        legged_motion, slower=4.0),
    'g1_step': Scene(
        'g1_step', 'G1 walking step',
        ('', 'The supporting foot takes the load as the other foot lifts.'),
        dict(position=[1.6, 2.8, 1.15], target=[0.4, 0.0, 0.75]),
        legged_motion, slower=4.0),
    'arms_cross': Scene(
        'arms_cross_safe@0', 'Two arms changing places',
        ('', 'The arms pass under the beam with 25 mm of clearance.'),
        dict(position=[0.45, -2.15, 1.05], target=[0.0, 0.0, 0.43]),
        arms_motion, slower=2.0),
    'quadrotor': Scene(
        'quadrotor3d_obstacles', 'Quadrotor obstacle course',
        ('The initial path runs straight through the obstacles.',
         'The quadrotor turns 120° as it passes the spheres.'),
        dict(position=[-2.95, -0.1, 8.4], target=[2.3, 1.0, 1.0]),
        quadrotor_motion, iterates=36, iterates_seconds=3.0,
        note='The six spheres define the obstacles.'),
    'hopper': Scene(
        'hopper_relaxed@7', 'One-meter hop',
        ('', 'The solver chooses when the foot leaves the ground.'),
        dict(position=[0.75, -2.0, 0.75], target=[0.5, 0.0, 0.42]),
        hopper_motion, slower=4.0),
    'pendulum': Scene(
        'readme_pendulum', 'Pendulum swing-up',
        ('Each snapshot shows a later time, from left to right.',
         'The pendulum swings back to gain speed before rising.'),
        dict(position=[3.5, -4.5, 2.4], target=[1.45, 0.0, 1.2]),
        pendulum_motion, slower=0.5, iterates=40, iterates_seconds=3.0),
    'cart_pole': Scene(
        'cart_pole_1', 'Cart-pole swing-up',
        ('Snapshots of one plan over time.',
         'The pole swings to the left before it rises.'),
        dict(position=[0.05, -3.85, 1.5], target=[-0.3, 0.0, 1.05]),
        cart_pole_motion, iterates=40, iterates_seconds=3.0),
    'double_pendulum': Scene(
        'cart_pole_2', 'Double pendulum swing-up',
        ('Snapshots of one plan over time.',
         'Both links end upright and at rest.'),
        dict(position=[0.1, -5.2, 1.8], target=[-0.25, 0.0, 1.27]),
        cart_pole_motion, iterates=40, iterates_seconds=3.0),
}


# Solving.


def split(entry, flat):
  """States and controls, one per node, of a flat vector."""
  if not isinstance(entry.problem, model.Staged):
    states, controls, _ = reintegrate.split(entry.problem, 0, flat)
    return states, controls
  _, states, controls = reintegrate._split_staged(  # pylint: disable=protected-access
      entry.problem, int(entry.id.partition('@')[2] or 0), flat)
  return states, controls


def step_length(problem):
  if isinstance(problem, model.Staged):
    return reintegrate._BUILT[problem.name][0].dt  # pylint: disable=protected-access
  return problem.duration / problem.horizon


def solve(scene, scratch):
  """A checked answer, and the iterates on the way to it."""
  export.compile_c(scene.entry.library, export.generate(scene.entry))
  answer, iterates = scratch / 'answer', scratch / 'iterates'
  command = [PROGRAMS / 'run_ocp_slop', scene.problem, answer, '120',
             *scene.options, f'iterates={iterates}']
  sequence = scene.entry.library.endswith('_relaxed')
  if sequence:  # The last of a few solves, each from the answer before.
    count = len(contact.LEVELS)
    first = int(scene.problem.partition('@')[2]) - count + 1
    command = [PROGRAMS / 'run_mpc_slop', scene.entry.library, answer, '30',
               *scene.options, f'first={first}', f'count={count}', 'shift=0']
    answer = scratch / f'answer.{count - 1}'
  subprocess.run([ROOT / 'tools/tw', 'hold', *command], check=True)
  done = subprocess.run(
      [PROGRAMS / 'check_ocp_solution', scene.problem, answer],
      capture_output=True, text=True, check=True)
  check = json.loads(done.stdout)
  if not check['kkt_1e-6']:
    sys.exit(f'{scene.problem}: the checker does not accept the answer')
  print(f"{scene.problem}: objective {check['objective']:.6g}, violation "
        f"{check['violation']:.1e}, accepted at 1e-6")
  flat = reintegrate.read_vector(answer, 'x')
  if sequence:
    form = getattr(contact, scene.entry.library.removesuffix('_relaxed'))()
    products = form.products(flat)[0].max()
    print(f'  largest product of a force and its partner {products:.1e}')
    if products > 1e-6:
      sys.exit(f'{scene.problem}: a force acts at a distance')
    return flat, []
  return flat, [np.array(line.split(), float) for line in iterates.open()]


def check_clearance(scene, states, dt):
  """Also between nodes, and for pairs that the problem leaves out."""
  if scene.entry.library not in collision.SCENES:
    return
  found = check_motion.motion(scene.entry.library).check(np.array(states), dt)
  print('  clearance in mm: ' + ', '.join(
      f'{k} {1e3 * v:.1f}' for k, v in found.items() if not isinstance(v, str)))
  if min(found[k] for k in ('nodes', 'between', 'others')) < 0:
    sys.exit(f'{scene.problem}: something touches')


def chosen_iterates(paths, count):
  """Which plans to keep: close together where they change, so that at an even
  pace nothing jumps. `paths` holds the points of the traces of every iterate."""
  change = np.abs(np.diff(paths, axis=0)).max(axis=(1, 2, 3))
  spent = np.concatenate([[0], np.cumsum(np.sqrt(change) + 0.02)])
  wanted = np.linspace(0, spent[-1], count)
  return sorted({int(np.argmin(np.abs(spent - w))) for w in wanted})


def make_motion(name, scene):
  with tempfile.TemporaryDirectory() as scratch:
    flat, rows = solve(scene, pathlib.Path(scratch))
  states, controls = split(scene.entry, flat)
  dt = step_length(scene.entry.problem)
  check_clearance(scene, states, dt)
  fields, tools = scene.extract(scene, states, controls)
  iterates = []
  plans = [split(scene.entry, row[3:])[0] for row in rows
           ] if scene.iterates else []
  paths = [np.swapaxes([tools['hands'](x, k) for k, x in enumerate(plan)], 0, 1)
           for plan in plans]
  for i in chosen_iterates(paths, scene.iterates) if plans else []:
    some = plans[i][::4]
    iterates.append(dict(
        iteration=int(rows[i][0]),
        frames=[tools['pose'](x, 4 * k) for k, x in enumerate(some)],
        touches=[tools['touches'](x, 4 * k) for k, x in enumerate(some)],
        traces=paths[i].tolist()))
  out = dict(
      name=name, title=scene.title, captions=scene.captions,
      note=scene.note, problem=scene.problem,
      camera=scene.camera, dt=dt, slower=scene.slower,
      num_iterations=int(rows[-1][0]) if rows else 0, iterates=iterates,
      iterates_seconds=scene.iterates_seconds, **fields)
  path = HERE / f'motions/{name}.json'
  path.write_text(json.dumps(out, separators=(',', ':')))
  print(f'  {path.relative_to(ROOT)}: {path.stat().st_size / 1e6:.2f} MB')


# Meshes.


CELL = 0.004  # Vertices in cubes of this size are merged.
CREASE = np.cos(np.deg2rad(40))
# Blender wrote these files with linear colours, which look too dark as they are.
LINEAR = ('ur_description',)
PLAIN = (0.16, 0.17, 0.19)  # For materials with a texture.


def read_collada(path):
  """[(triangles (n, 3, 3), colour)] of a Collada file. Logos have the colour
  None. Only what the files here use: triangles, polylists, colours, and node transforms."""
  root = ET.parse(path).getroot()
  space = root.tag[:root.tag.index('}') + 1]
  tag = lambda name: space + name
  by_id = {e.get('id'): e for e in root.iter() if e.get('id')}
  look = lambda url: by_id[url.removeprefix('#')]
  numbers = lambda e, kind=float: np.array((e.text or '').split(), kind)
  unit = root.find(f'{tag("asset")}/{tag("unit")}')
  scale = float(unit.get('meter', 1)) if unit is not None else 1.0

  def colour(material):
    if 'logo' in material.get('name', '').lower():
      return None
    effect = look(material.find(tag('instance_effect')).get('url'))
    diffuse = next(effect.iter(tag('diffuse')), None)
    value = None if diffuse is None else diffuse.find(tag('color'))
    return PLAIN if value is None else tuple(np.round(numbers(value)[:3], 3))

  def points(source):
    source = look(source)
    if source.tag == tag('vertices'):
      source = look(next(i.get('source') for i in source.iter(tag('input'))
                         if i.get('semantic') == 'POSITION'))
    return numbers(source.find(tag('float_array'))).reshape(-1, 3)

  def faces(mesh, bound):
    for part in mesh:
      if part.tag not in (tag('triangles'), tag('polylist')):
        continue
      inputs = part.findall(tag('input'))
      stride = 1 + max(int(i.get('offset')) for i in inputs)
      vertex = next(i for i in inputs if i.get('semantic') == 'VERTEX')
      index = numbers(part.find(tag('p')), int).reshape(-1, stride)[
          :, int(vertex.get('offset'))]
      corners = points(vertex.get('source'))[index]
      if part.tag == tag('polylist'):
        sizes, at, fan = numbers(part.find(tag('vcount')), int), 0, []
        for size in sizes:
          fan += [(at, at + i, at + i + 1) for i in range(1, size - 1)]
          at += size
        corners = corners[np.array(fan)]
      yield corners.reshape(-1, 3, 3), bound.get(part.get('material'), PLAIN)

  out = []

  def visit(node, pose):
    for e in node:
      local = np.eye(4)
      if e.tag == tag('matrix'):
        local = numbers(e).reshape(4, 4)
      elif e.tag == tag('translate'):
        local[:3, 3] = numbers(e)
      elif e.tag == tag('scale'):
        local[:3, :3] = np.diag(numbers(e))
      elif e.tag == tag('rotate'):
        *axis, angle = numbers(e)
        local[:3, :3] = pin.exp3(np.deg2rad(angle) * np.array(axis))
      pose = pose @ local
    for e in node.findall(tag('instance_geometry')):
      bound = {i.get('symbol'): colour(look(i.get('target')))
               for i in e.iter(tag('instance_material'))}
      for corners, shade in faces(look(e.get('url')).find(tag('mesh')), bound):
        out.append((scale * (corners @ pose[:3, :3].T + pose[:3, 3]), shade))
    for child in node.findall(tag('node')):
      visit(child, pose)
  visit(look(root.find(f'{tag("scene")}/{tag("instance_visual_scene")}').get(
      'url')), np.eye(4))
  return out


def shape_triangles(shape):
  """[(triangles, colour)] of a visual shape, in the axes of its joint."""
  known = np.asarray(shape.geometry.vertices())
  if shape.meshPath.lower().endswith('.dae'):
    parts = read_collada(shape.meshPath)
    if any(name in shape.meshPath for name in LINEAR):
      parts = [(p, tuple(np.round(np.array(c)**(1 / 2.2), 3))) for p, c in parts]
  else:
    index = np.array([[t[0], t[1], t[2]] for t in (
        shape.geometry.tri_indices(i) for i in range(shape.geometry.num_tris))])
    parts = [(known[index], tuple(np.round(shape.meshColor[:3], 3)))]
  # Pinocchio reads the same files with Assimp.
  mine = np.concatenate([p.reshape(-1, 3) for p, _ in parts])
  for side in (np.min, np.max):
    assert np.allclose(side(mine, axis=0), side(known, axis=0), atol=1e-4), (
        shape.meshPath)
  scale, pose = np.asarray(shape.meshScale).ravel(), shape.placement
  return [((p * scale) @ pose.rotation.T + pose.translation, c)
          for p, c in parts]


def reduce(corners):
  """Merges close vertices and drops what collapses. Returns points and faces."""
  points = corners.reshape(-1, 3)
  _, cell = np.unique(np.floor(points / CELL).astype(int), axis=0,
                      return_inverse=True)
  cell = cell.ravel()
  sums = np.zeros((cell.max() + 1, 3))
  np.add.at(sums, cell, points)
  faces = cell.reshape(-1, 3)
  a, b, c = faces.T
  faces = faces[(a != b) & (b != c) & (c != a)]
  # The same three corners once.
  _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
  return sums / np.bincount(cell)[:, None], faces[np.sort(first)]


def shade(points, faces):
  """One vertex per corner and smooth patch: points, normals and faces."""
  a, b, c = points[faces].transpose(1, 0, 2)
  area = np.cross(b - a, c - a)
  size = np.linalg.norm(area, axis=1)
  faces, area = faces[size > 0], area[size > 0]
  unit = area / np.linalg.norm(area, axis=1)[:, None]
  around = [[] for _ in points]
  for f, face in enumerate(faces):
    for v in face:
      around[v].append(f)
  known, positions, normals, out = {}, [], [], []
  for f, face in enumerate(faces):
    for v in face:
      near = np.array(around[v])
      normal = area[near[unit[near] @ unit[f] >= CREASE]].sum(axis=0)
      normal /= np.linalg.norm(normal)
      key = v, *np.round(normal * 40).astype(int)
      if key not in known:
        known[key] = len(positions)
        positions.append(points[v])
        normals.append(normal)
      out.append(known[key])
  return np.array(positions), np.array(normals), np.array(out)


def erase(letters, points, normals):
  """Shades inlaid letters like the smooth surface around them."""
  letters = np.unique(np.round(letters.reshape(-1, 3), 3), axis=0)
  gap = lambda p, others: np.linalg.norm(others - p, axis=1)
  close = [i for i, p in enumerate(points) if gap(p, letters).min() < 0.006]
  smooth = normals.copy()
  for i in close:
    mean = normals[gap(points[i], points) < 0.02]
    mean = mean[mean @ normals[i] > 0].sum(axis=0) if len(mean) else normals[i]
    smooth[i] = mean / np.linalg.norm(mean)
  return smooth


def pack(array, kind):
  return base64.b64encode(np.asarray(array).astype(kind).tobytes()).decode()


def make_model(robot):
  known, shapes = pinocchio_robot(robot)
  parts, letters = {}, {}
  for shape in shapes.geometryObjects:
    if 'logo' in shape.name:
      continue
    found = shape_triangles(shape)
    # Letters take the colour of the largest part.
    main = max((p for p in found if p[1]), key=lambda p: len(p[0]))[1]
    for corners, colour in found:
      if colour is None:
        letters[shape.parentJoint, main] = corners
      colour = colour or main
      parts.setdefault((shape.parentJoint, colour), []).append(corners)
  meshes, count = [], 0
  for (joint, colour), corners in parts.items():
    points, normals, index = shade(*reduce(np.concatenate(corners)))
    if not len(index):
      continue
    if (joint, colour) in letters:
      normals = erase(letters[joint, colour], points, normals)
    count += len(index) // 3
    # Positions in units of 0.05 mm.
    meshes.append(dict(
        body=joint, color=tidy(colour, 3), points=pack(points / 5e-5, '<i2'),
        normals=pack(normals * 127, '<i1'),
        index=pack(index, '<u2' if len(points) < 65536 else '<u4'),
        wide=len(points) >= 65536))
    assert np.abs(points).max() / 5e-5 < 32767
  path = HERE / f'models/{robot}.json'
  path.write_text(json.dumps(dict(bodies=known.njoints, unit=5e-5,
                                  meshes=meshes), separators=(',', ':')))
  print(f'{path.relative_to(ROOT)}: {count} triangles, '
        f'{path.stat().st_size / 1e6:.2f} MB')


# Recording.


def record(name, folder, width, height, fps):
  """Lets headless Chrome draw every frame and send it back."""
  done = threading.Event()

  class Handler(http.server.SimpleHTTPRequestHandler):

    def __init__(self, *args):
      super().__init__(*args, directory=str(HERE))

    def log_message(self, *_):
      pass

    def do_POST(self):  # pylint: disable=invalid-name
      body = self.rfile.read(int(self.headers['Content-Length']))
      if self.path == '/done':
        done.message = body.decode()
        done.set()
      else:
        (folder / f'{int(self.path[1:]):04d}.png').write_bytes(body)
      self.send_response(204)
      self.end_headers()

  server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
  threading.Thread(target=server.serve_forever, daemon=True).start()
  url = (f'http://127.0.0.1:{server.server_port}/index.html?record=1&width='
         f'{width}&height={height}&fps={fps}#{name}')
  with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
    chrome = subprocess.Popen(
        [CHROME, '--headless=new', f'--user-data-dir={profile}',
         '--no-first-run', '--disable-extensions', '--disable-sync',
         '--disable-background-networking', '--disable-component-update',
         url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
      if not done.wait(280):
        sys.exit(f'{name}: the page did not finish')
    finally:
      chrome.terminate()
      chrome.wait()
      server.shutdown()
  if done.message != 'ok':
    sys.exit(f'{name}: {done.message}')


def ffmpeg(frames, fps, *options):
  subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps),
                  '-i', str(frames / '%04d.png'), *map(str, options)],
                 check=True)


def make_picture(name, video):
  with tempfile.TemporaryDirectory() as folder:
    frames, path = pathlib.Path(folder), HERE / f'pictures/{name}.gif'
    record(name, frames, 720, 405, 25)
    ffmpeg(frames, 25, '-filter_complex',
           'split[a][b];[a]palettegen=max_colors=160:stats_mode=full[p];'
           '[b][p]paletteuse=dither=none:diff_mode=rectangle', '-loop', 0, path)
    count = len(list(frames.glob('*.png')))
    print(f'{path.relative_to(ROOT)}: {count / 25:.1f} s, '
          f'{path.stat().st_size / 1e6:.2f} MB')
  if video:
    with tempfile.TemporaryDirectory() as folder:
      frames, path = pathlib.Path(folder), CACHE / f'visuals/{name}.mp4'
      path.parent.mkdir(exist_ok=True)
      record(name, frames, 1280, 720, 50)
      ffmpeg(frames, 50, '-c:v', 'libx264', '-crf', 20, '-pix_fmt', 'yuv420p',
             '-movflags', '+faststart', path)
      print(f'{path}: {path.stat().st_size / 1e6:.2f} MB')


def main():
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  parser.add_argument('names', nargs='*', metavar='name', help=', '.join(SCENES))
  parser.add_argument('--steps', default='solve,models,record')
  parser.add_argument('--video', action='store_true')
  args = parser.parse_args()
  names, steps = args.names or list(SCENES), args.steps.split(',')
  for folder in ('motions', 'models', 'pictures'):
    (HERE / folder).mkdir(exist_ok=True)
  if 'solve' in steps:
    for name in names:
      make_motion(name, SCENES[name])
  if 'models' in steps:
    used = [m for n in names for m in json.loads(
        (HERE / f'motions/{n}.json').read_text())['models']]
    for robot in dict.fromkeys(m for m in used if isinstance(m, str)):
      make_model(robot)
  if 'record' in steps:
    for name in names:
      make_picture(name, args.video)


if __name__ == '__main__':
  main()
