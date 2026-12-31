#!/usr/bin/env python3
"""Compares rigid_body.py, and what problems/proxddp.py adds to it, with
Pinocchio at random states. Prints the largest relative errors and fails above
1e-9.

  ~/.cache/talweg/venv/bin/python bench/ocp/check_rigid_body.py
"""

import pathlib
import sys

VENV = pathlib.Path.home() / '.cache/talweg/venv/bin/python'
if sys.prefix == sys.base_prefix and VENV.exists():
  import os
  os.execv(VENV, [str(VENV), __file__, *sys.argv[1:]])

# pylint: disable=wrong-import-position
import casadi as ca
import numpy as np
import pinocchio as pin

import rigid_body
from problems import proxddp


def error(ours, theirs):
  ours, theirs = np.asarray(ours), np.asarray(theirs)
  return np.max(np.abs(ours.reshape(theirs.shape) - theirs)) / max(
      1.0, np.max(np.abs(theirs)))


def reference_model(path, robot):
  model = pin.buildModelFromUrdf(str(rigid_body.robot_file(path)),
                                 pin.JointModelFreeFlyer())
  model.gravity.linear = np.array([0, 0, -rigid_body.G])
  names = [b.name for b in robot.joints]
  locked = [i for i in range(2, model.njoints) if model.names[i] not in names]
  model = pin.buildReducedModel(model, locked, pin.neutral(model))
  assert list(model.names)[2:] == names, 'joint order'
  return model


def check(path, make, trials=20):
  robot = make()
  model = reference_model(path, robot)
  data, random = model.createData(), np.random.default_rng(0)
  q, v, a = (ca.SX.sym(*s) for s in (
      ('q', robot.nq), ('v', robot.nv), ('a', robot.nv)))
  f = ca.SX.sym('f', 6, len(robot.frames))
  forces = {n: (f[:3, i], f[3:, i]) for i, n in enumerate(robot.frames)}
  tau = robot.inverse_dynamics(q, v, a, forces)
  plain = robot.inverse_dynamics(q, v, a)
  velocities = robot.frame_velocities(q, v)
  functions = dict(
      tau=ca.Function('tau', [q, v, a, f], [tau]),
      bias=ca.Function('bias', [q, v], [
          robot.inverse_dynamics(q, v, ca.SX.zeros(robot.nv))]),
      mass=ca.Function('mass', [q], [ca.jacobian(plain, a)]),
      feet=ca.Function('feet', [q], [
          ca.horzcat(*robot.frame_positions(q).values())]),
      axes=ca.Function('axes', [q], [
          ca.horzcat(*(robot.frame_axes(q, n) for n in robot.frames))]),
      poses=ca.Function('poses', [q], [ca.horzcat(*(
          ca.horzcat(*pose) for pose in robot.frame_poses(
              q[7:], (rigid_body.rotation(q[3:7]), q[:3])).values()))]),
      jacobian=ca.Function('jacobian', [q], [
          ca.jacobian(ca.vertcat(*velocities[n]), v) for n in robot.frames]),
      step=ca.Function('step', [q, v], [robot.integrate(q, v)]))
  worst = {}

  def record(key, ours, theirs):
    worst[key] = max(worst.get(key, 0.0), error(ours, theirs))

  record('total mass', robot.mass, np.array(pin.computeTotalMass(model)))
  for _ in range(trials):
    qn = np.concatenate([random.normal(size=7),
                         random.uniform(-1.5, 1.5, robot.nj)])
    qn[3:7] /= np.linalg.norm(qn[3:7])
    vn, an = random.normal(size=robot.nv), 5 * random.normal(size=robot.nv)
    fn = 50 * random.normal(size=(6, len(robot.frames)))
    record('mass matrix', functions['mass'](qn),
           pin.crba(model, data, qn, pin.Convention.WORLD) + 0.0)
    record('bias forces', functions['bias'](qn, vn),
           pin.rnea(model, data, qn, vn, 0 * an))
    pin.framesForwardKinematics(model, data, qn)
    pin.computeJointJacobians(model, data, qn)
    tau_n = pin.rnea(model, data, qn, vn, an)
    feet = functions['feet'](qn)
    axes = np.asarray(functions['axes'](qn))
    poses = np.asarray(functions['poses'](qn))
    jacobians = functions['jacobian'].call([qn])
    for i, name in enumerate(robot.frames):
      frame = model.getFrameId(name, pin.FrameType.BODY)
      pose = data.oMf[frame]
      record('foot positions', feet[:, i], pose.translation)
      record('foot axes', axes[:, 3 * i:3 * i + 3], pose.rotation)
      record('frame poses', poses[:, 4 * i:4 * i + 4], pose.homogeneous[:3])
      world = pin.getFrameJacobian(model, data, frame,
                                   pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
      # Ours are in the axes of the body that carries the frame.
      carrier = pose.rotation @ robot.frames[name][1].T
      turn = np.kron(np.eye(2), carrier.T)
      record('foot Jacobians', jacobians[i], turn @ world)
      tau_n = tau_n - world.T @ fn[:, i]
    record('inverse dynamics', functions['tau'](qn, vn, an, fn), tau_n)
    # Pinocchio moves the base along a screw, so compare without rotation, and
    # the rotation by itself.
    step = 0.1 * vn
    moved = np.asarray(functions['step'](qn, step)).ravel()
    record('steps', moved[3:], pin.integrate(model, qn, step)[3:])
    straight = np.concatenate([step[:3], 0 * step[3:6], step[6:]])
    record('steps', functions['step'](qn, straight),
           pin.integrate(model, qn, straight))
  print(f'{path}: {robot.nq} + {robot.nv} states, {robot.mass:.2f} kg')
  for key, value in worst.items():
    print(f'  {key:<18}{value:.1e}')
  return max(worst.values()) < 1e-9


def check_proxddp(trials=20):
  """Accelerations of the arms, and the coordinates and contacts of Solo-12."""
  random, worst = np.random.default_rng(0), {}
  for path, make in rigid_body.ROBOTS.items():
    robot = make()
    if make not in (rigid_body.ur5, rigid_body.ur10, rigid_body.solo12):
      continue
    model = reference_model(path, robot)
    data = model.createData()
    if make is not rigid_body.solo12:
      arm = proxddp.Arm(robot)
      q, v, tau = (ca.SX.sym(s, arm.n) for s in ('q', 'v', 'tau'))
      f = ca.Function('f', [q, v, tau], [arm.acceleration(q, v, tau)])
      for _ in range(trials):
        qn, vn, tn = random.uniform(-1.5, 1.5, (3, arm.n))
        full = np.concatenate([[0, 0, 0, 0, 0, 0, 1], qn])
        still = np.zeros(6)
        mass = pin.crba(model, data, full, pin.Convention.WORLD)[6:, 6:]
        bias = pin.rnea(model, data, full, np.concatenate([still, vn]),
                        np.zeros(arm.n + 6))[6:]
        worst['arm accelerations'] = max(
            worst.get('arm accelerations', 0.0),
            error(f(qn, vn, tn), np.linalg.solve(mass, tn - bias)))
      continue
    solo = proxddp.Solo()
    x, u, q, v, a, pushes = solo.symbols(proxddp.FEET)
    spin, still = solo.twist(q, v), ca.vertcat(*solo.grip(
        q, v, a, proxddp.FEET))
    f = ca.Function('f', [x, u], [
        solo.full(q), ca.vertcat(spin, v[6:]),
        ca.vertcat(ca.jtimes(spin, q, v) + ca.jtimes(spin, v, a), a[6:]),
        solo.forces(q, v, a, pushes), still])
    where = np.asarray(solo.feet(solo.stand))
    for _ in range(trials):
      qn, vn, an = random.uniform(-1.0, 1.0, (3, solo.nv))
      push = random.normal(size=(4, 3))
      state = np.concatenate([qn, vn])
      full, rates, slopes, forces, grip = (np.asarray(r).ravel() for r in f(
          state, np.concatenate([an, push.ravel()])))
      # Along the motion, by differences: the rates of the coordinates.
      h = 1e-5
      ends = [np.asarray(f(np.concatenate([qn + s * h * vn, vn + s * h * proxddp.ACC * an]),
                           np.zeros(u.numel()))[0]).ravel() for s in (-1, 1)]
      record = {'Solo-12 rates (differences, / 1e4)': 1e-4 * error(
          rates, pin.difference(model, *ends) / (2 * h))}
      expected = pin.rnea(model, data, full, rates, slopes)
      pin.computeJointJacobians(model, data, full)
      pin.forwardKinematics(model, data, full, rates, slopes)
      pin.updateFramePlacements(model, data)
      for i, name in enumerate(proxddp.FEET):
        frame = model.getFrameId(name, pin.FrameType.BODY)
        axes = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        expected = expected - pin.getFrameJacobian(
            model, data, frame, axes)[:3].T @ (solo.weight * push[i])
        speed = pin.getFrameVelocity(model, data, frame, axes).linear
        acc = pin.getFrameClassicalAcceleration(model, data, frame, axes).linear
        gap = data.oMf[frame].translation - where[:, i]
        record['Solo-12 contacts'] = max(
            record.get('Solo-12 contacts', 0.0), error(
                grip[3 * i:3 * i + 3],
                (acc + 2 * np.sqrt(1e3) * speed) / 1e3 + gap))
      record['Solo-12 forces'] = error(forces, expected)
      for key, value in record.items():
        worst[key] = max(worst.get(key, 0.0), value)
  print('problems/proxddp.py')
  for key, value in worst.items():
    print(f'  {key:<36}{value:.1e}')
  return max(worst.values()) < 1e-9


if __name__ == '__main__':
  sys.exit(not all([*(check(*item) for item in rigid_body.ROBOTS.items()),
                    check_proxddp()]))
