#!/usr/bin/env python3
"""Checks problems/contact.py against other sources, at random points.

  Push Box, Push T, Cart Transport   The formulas of IMPACT's own Python tasks,
      from a clone at the pinned commit in ~/.cache/talweg/impact/repo. Only the
      methods that hold formulas are read out of the files and run; nothing else
      of that repository is, and its solver is not needed.
  Cartpole, Hopper                   Lagrange's equations, from energies that are
      written down here, with derivatives by CasADi.
"""

import ast
import pathlib
import subprocess
import sys

VENV = pathlib.Path.home() / '.cache/talweg/venv/bin/python'
if sys.prefix == sys.base_prefix and VENV.exists():
  import os
  os.execv(VENV, [str(VENV), __file__, *sys.argv[1:]])

# pylint: disable=wrong-import-position
import math

import casadi as ca
import numpy as np

import model  # pylint: disable=unused-import
from problems import contact

REPO = pathlib.Path.home() / '.cache/talweg/impact/repo'
COMMIT = 'a8333bea8d4e7d5c1960b3227edf0a294629b47e'
FORMULAS = ('__init__', '_split', '_lam_mag', '_gap', '_friction_limit',
            'dynamics', 'G', 'H', 'eq', 'ineq')


def impact_task(file, name):
  """An object with the formula methods of one of IMPACT's task classes."""
  tree = ast.parse((REPO / 'python/examples' / file / 'task.py').read_text())
  task = next(n for n in tree.body
              if isinstance(n, ast.ClassDef) and n.name == name)
  task.bases, task.keywords = [], []
  task.body = [n for n in task.body
               if isinstance(n, ast.FunctionDef) and n.name in FORMULAS]
  space = {'ca': ca, 'np': np, 'math': math}
  exec(compile(ast.Module([task], []), file, 'exec'), space)  # pylint: disable=exec-used
  return space[name]()


def worst(ours, theirs, sizes, trials=200, seed=0):
  random = np.random.default_rng(seed)
  symbols = [ca.SX.sym('a', n) for n in sizes]
  f = ca.Function('f', symbols, [ca.vertcat(*ours(*symbols)),
                                 ca.vertcat(*theirs(*symbols))])
  out = 0.0
  for _ in range(trials):
    a, b = (np.asarray(v).ravel() for v in f(*(random.normal(size=n)
                                               for n in sizes)))
    assert a.shape == b.shape
    out = max(out, np.max(np.abs(a - b) / (1 + np.abs(b))))
  return out


def check_impact(problem, file, name):
  task = impact_task(file, name)
  dt = task.dt

  def ours(x, u):
    first, second = problem.pairs(x, u)
    return [problem.step(x, u), *first, *second, *problem.equal(x, u)]

  def theirs(x, u):
    return [x + dt * task.dynamics(x, u), task.G(x, u), task.H(x, u),
            task.eq(x, u) if hasattr(task, 'eq') else []]
  error = worst(ours, theirs, (problem.nx, problem.nu))
  # Inequalities, <= 0 there. The box has its limits among the pairs.
  if hasattr(task, 'ineq'):
    x, u = ca.SX.sym('x', problem.nx), ca.SX.sym('u', problem.nu)
    mine = [*problem.positive(x, u)]
    for part in problem.pairs(x, u):
      mine += part
    f = ca.Function('f', [x, u], [ca.vertcat(*mine), -task.ineq(x, u)])
    random = np.random.default_rng(1)
    points = [[np.asarray(v).ravel() for v in f(
        random.normal(size=problem.nx), random.normal(size=problem.nu))]
              for _ in range(20)]
    a, b = (np.array(p) for p in zip(*points))
    for j in range(b.shape[1]):  # Each of theirs is one of ours.
      error = max(error, np.min(np.max(np.abs(a - b[:, j:j + 1]), axis=0)))
  # Moving the plane so that the goal is zero must change nothing.
  if problem.nx == 3:
    shift = np.array([0.3, -0.2, 0.7])
    c, s = np.cos(shift[2]), np.sin(shift[2])

    def moved(x):
      return ca.vertcat(c * x[0] - s * x[1] + shift[0],
                        s * x[0] + c * x[1] + shift[1], x[2] + shift[2])
    error = max(error, worst(
        lambda x, u: [moved(problem.step(x, u))],
        lambda x, u: [moved(x) + dt * task.dynamics(moved(x), u)],
        (problem.nx, problem.nu)))
  print(f'  {problem.name:<16} against IMPACT      {error:.1e}')
  return error < 1e-12


def check_energy(problem, energy, force):
  """Accelerations against d/dt dL/dv - dL/dq = force(q, u) for L(q, v)."""
  n = problem.nx // 2

  def residual(x, u):
    q, v = x[:n], x[n:]
    acc = problem.ode(x, u)[n:]
    lagrangian = energy(q, v)
    momentum = ca.gradient(lagrangian, v)
    return [ca.jtimes(momentum, q, v) + ca.jtimes(momentum, v, acc)
            - ca.gradient(lagrangian, q)]
  error = worst(residual, lambda x, u: [force(x[:n], u)],
                (problem.nx, problem.nu))
  print(f'  {problem.name:<16} against Lagrange    {error:.1e}')
  return error < 1e-9


def cartpole_energy(q, v):
  tip = ca.vertcat(q[0] + 0.6 * ca.sin(q[1]), 0.6 * ca.cos(q[1]))
  speed = ca.jtimes(tip, q, v)
  return 0.5 * v[0]**2 + 0.05 * ca.sumsqr(speed) - 0.1 * 9.81 * tip[1]


def cartpole_force(q, u):
  tip = q[0] + 0.6 * ca.sin(q[1])
  return ca.vertcat(u[0], 0) + ca.gradient(tip, q) * (u[1] - u[2])


def _foot(q):
  return ca.vertcat(q[0] + q[3] * ca.sin(q[2]), q[1] - q[3] * ca.cos(q[2]))


def hopper_energy(q, v):
  speed = ca.jtimes(_foot(q), q, v)
  return (1.5 * (v[0]**2 + v[1]**2) + 0.06 * v[2]**2 + 0.15 * ca.sumsqr(speed)
          - 9.81 * (3.0 * q[1] + 0.3 * _foot(q)[1]))


def hopper_force(q, u):
  ground = 10 * ca.vertcat(u[3] - u[4], u[2])
  return ca.vertcat(0, 0, 10 * u[0], 100 * u[1]) + ca.jacobian(
      _foot(q), q).T @ ground


def main():
  commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                          capture_output=True, text=True, check=True)
  assert commit.stdout.strip() == COMMIT, 'another commit of IMPACT'
  return all([
      check_impact(contact.push_box(), 'box', 'BoxPushing'),
      check_impact(contact.push_t(), 'push_t', 'PushT'),
      check_impact(contact.cart_transport(), 'cart_transporter',
                   'CartTransporter'),
      check_energy(contact.cartpole_walls(), cartpole_energy, cartpole_force),
      check_energy(contact.hopper(), hopper_energy, hopper_force)])


if __name__ == '__main__':
  sys.exit(not main())
