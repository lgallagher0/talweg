#!/usr/bin/env python3
"""Checks solutions of the robot problems: whether the constraints are
independent, and whether the motion makes sense.

  bench/ocp/check_whole_body.py bench/raw/ocp-ipopt-strict-robots.jsonl [id...]

Needs the solutions that nlp.py keeps in ~/.cache/talweg/results, so give it
results of a solver that is cached. Prints, per problem:

  sizes     variables, equalities, inequalities
  sigma     smallest singular value of the equalities' Jacobian, and with the
            active inequalities, for rows of length one. Zero means that some
            constraint follows from others.
  slip      how far planted feet drift, in mm, because only their velocities at
            the nodes are zero
  middle    largest force missing from the base halfway between nodes, as a
            fraction of the weight: what the equalities at the nodes leave open
  torque, friction   largest use of the limits, 1 at the limit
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

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
import nlp
import registry
import reintegrate
from common import results


def find_solution(record):
  """The cached solution with this record's objective and iterations."""
  folder = nlp.CACHE / 'results' / record['solver'].split('-')[0]
  found = []
  for path in folder.glob(f'{record["problem"]}*'):
    header = nlp.read_solution_header(path)
    if (path.suffix != '.json' and header.get('solve_seconds')
        and float(header['solve_seconds']) == record['time']):
      found.append(path)
  return found[0] if found else None


def split(kinds, data, flat):
  out, at = [], 0
  for kind in data['stage_kind']:
    nx, nu = kinds[kind].nx, kinds[kind].nu
    out.append((flat[at:at + nx], flat[at + nx:at + nx + nu]))
    at += nx + nu
  return out


def independence(kinds, data, points, tolerance=1e-5):
  """(variables, equalities, inequalities, sigma, sigma with active rows)."""
  functions = []
  for kind in kinds:
    rows = kind.constraints
    exprs = [rows, ca.jacobian(rows, kind.v)]
    if kind.dynamics is not None:
      exprs.append(ca.jacobian(kind.dynamics, kind.v))
    functions.append(ca.Function('f', [kind.v], exprs))
  starts = np.cumsum([0] + [len(x) + len(u) for x, u in points])
  n, nx = starts[-1], len(points[0][0])
  equal, active, inequalities, c_at = [], [], 0, 0
  lower, upper = [], []
  x_at = u_at = 0
  for k, (x, u) in enumerate(points):
    kind = data['stage_kind'][k]
    size = kinds[kind].constraints.numel()
    out = [np.asarray(a) for a in functions[kind](np.concatenate([x, u]))]

    def wide(block):
      row = np.zeros((block.shape[0], n))
      row[:, starts[k]:starts[k + 1]] = block
      return row
    if len(out) > 2:
      gap = wide(out[2])
      gap[:, starts[k + 1]:starts[k + 1] + nx] -= np.eye(nx)
      equal.append(gap)
    low, high = (np.asarray(data[key][c_at:c_at + size])
                 for key in ('c_lower', 'c_upper'))
    c_at += size
    value, rows = out[0].ravel(), wide(out[1])
    same = low == high
    equal.append(rows[same])
    free = np.isinf(low) & np.isinf(high)
    inequalities += int(np.sum(~same & ~free))
    near = ~same & (np.minimum(value - low, high - value) < tolerance)
    active.append(rows[near])
    low = np.concatenate([data['x_lower'][x_at:x_at + nx],
                          data['u_lower'][u_at:u_at + len(u)]])
    high = np.concatenate([data['x_upper'][x_at:x_at + nx],
                           data['u_upper'][u_at:u_at + len(u)]])
    x_at, u_at = x_at + nx, u_at + len(u)
    value = np.concatenate([x, u])
    near = np.minimum(value - low, high - value) < tolerance
    if k == 0:
      near[:nx] = False
    active.append(wide(np.eye(len(value))[near]))
  # The first state is given.
  equal = np.vstack(equal)[:, nx:]
  every = np.vstack([equal, np.vstack(active)[:, nx:]])

  def smallest(rows):
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    rows = rows / np.maximum(norms, 1e-300)
    values = np.linalg.eigvalsh(rows @ rows.T)
    return float(np.sqrt(max(values[0], 0.0))), int(np.sum(values < 1e-14))
  del lower, upper
  return n - nx, len(equal), inequalities, smallest(equal), smallest(every)


def motion(legged, names, data, points):
  """Slip in metres, and the largest missing force, torque and friction."""
  slip = middle = torque = friction = 0.0
  gaps = {}
  for k, (x, u) in enumerate(points[:-1]):
    feet = names[data['stage_kind'][k]].partition('_')[0].removeprefix('push')
    stance = tuple(int(c) for c in feet)
    if stance not in gaps:
      xs, us = ca.SX.sym('x', len(x)), ca.SX.sym('u', len(u))
      cones = legged.split_forces(us, stance)[1].values()
      gaps[stance] = ca.Function('gap', [xs, us], [
          legged.dynamics_gap(xs, us, stance),
          ca.vertcat(0, *(ca.sqrt(ca.sumsqr(f[:2])) / f[2] for f in cones))])
    after = points[k + 1][0]
    before, later = (np.asarray(legged.foot_points(p[:legged.nq]))
                     for p in (x, after))
    if stance:
      here = np.linalg.norm((later - before)[:, list(stance)], axis=0)
      slip = max(slip, here.max())
    tau, share = gaps[stance](x, u)
    torque = max(torque, np.max(np.abs(np.asarray(tau).ravel()[6:])
                                / legged.torque))
    friction = max(friction, float(ca.mmax(share)) / legged.friction)
    half = (x + after) / 2
    half[3:7] /= np.linalg.norm(half[3:7])
    tau, _ = gaps[stance](half, u)
    middle = max(middle, np.max(np.abs(np.asarray(tau).ravel()[:3]))
                 / legged.weight)
  return 1e3 * slip, middle, torque, friction


def main():
  from problems import whole_body  # pylint: disable=import-outside-toplevel
  entries, only = registry.entries(), sys.argv[2:]
  for record in results.read(sys.argv[1]):
    name = record['problem']
    if only and name not in only:
      continue
    path = find_solution(record)
    if path is None:
      print(f'{name}: no cached solution')
      continue
    built = entries[name].problem.build()
    data = built.instances[int(name.partition('@')[2] or 0)]
    points = split(built.kinds, data, reintegrate.read_vector(path, 'x'))
    n, m, p, (sigma, lost), (tight, tight_lost) = independence(
        built.kinds, data, points)
    line = (f'{name:<24}{n:>6} {m:>5} {p:>5}  sigma {sigma:.1e} ({lost} lost) '
            f'active {tight:.1e} ({tight_lost} lost)')
    maker = getattr(whole_body, name.split('_')[0], None)
    if maker:
      slip, middle, torque, friction = motion(
          maker(), [k.name for k in built.kinds], data, points)
      line += (f'  slip {slip:.2f} mm  middle {middle:.2f}  torque '
               f'{torque:.2f}  friction {friction:.2f}')
    print(line, flush=True)


if __name__ == '__main__':
  main()
