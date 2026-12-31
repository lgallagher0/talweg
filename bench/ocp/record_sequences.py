#!/usr/bin/env python3
"""Records the closed loops behind the sequences in problems/mpc.py, in
sequences.json. Everything that compares solvers depends on these states, so run
this only if a sequence itself changes.

  bench/ocp/record_sequences.py [name...]

Each problem is solved by CasADi's IPOPT, starting from the previous solution.
"""

import json
import os
import pathlib
import sys

VENV = pathlib.Path.home() / '.cache/talweg/venv/bin/python'
if sys.prefix == sys.base_prefix and VENV.exists():
  os.execv(VENV, [str(VENV), __file__, *sys.argv[1:]])

# pylint: disable=wrong-import-position
import casadi as ca
import numpy as np

from problems import mpc


def functions(kinds):
  out = []
  for kind in kinds:
    exprs = [ca.sumsqr(kind.residuals) / 2 + (
        kind.cost if kind.cost is not None else 0), kind.constraints]
    if kind.dynamics is not None:
      exprs.append(kind.dynamics)
    out.append(ca.Function(kind.name, [kind.v], exprs))
  return out


def make_solver(kinds, stages, order, solvers):
  if order in solvers:
    return solvers[order]
  variables = [ca.MX.sym('v', kinds[k].v.numel()) for k in order]
  objective, rows, nx = 0, [], kinds[0].nx
  for i, k in enumerate(order):
    out = stages[k](variables[i])
    objective += out[0]
    if len(out) > 2:
      rows.append(out[2] - variables[i + 1][:nx])
    rows.append(out[1])
  solvers[order] = ca.nlpsol('solver', 'ipopt', {
      'x': ca.vertcat(*variables), 'f': objective, 'g': ca.vertcat(*rows)}, {
          'print_time': False, 'ipopt.print_level': 0, 'ipopt.sb': 'yes',
          'ipopt.tol': 1e-8, 'ipopt.max_iter': 300})
  return solvers[order]


def arrange(kinds, data):
  """Per-stage data as vectors over all variables and rows, with the guess."""
  nx, order = kinds[0].nx, data['stage_kind']
  out = {key: [] for key in ('lbx', 'ubx', 'lbg', 'ubg', 'x0')}
  at = dict(x=0, u=0, c=0)
  for i, k in enumerate(order):
    sizes = dict(x=nx, u=kinds[k].nu, c=kinds[k].constraints.numel())
    part = lambda key: data[key][at[key[0]]:at[key[0]] + sizes[key[0]]]
    if i == 0:
      out['lbx'] += data['initial_state']
      out['ubx'] += data['initial_state']
    else:
      out['lbx'] += part('x_lower')
      out['ubx'] += part('x_upper')
    out['lbx'] += part('u_lower')
    out['ubx'] += part('u_upper')
    out['x0'] += [*part('x_guess'), *part('u_guess')]
    if i + 1 < len(order):
      out['lbg'] += [0.0] * nx
      out['ubg'] += [0.0] * nx
    out['lbg'] += part('c_lower')
    out['ubg'] += part('c_upper')
    at = {key: at[key] + sizes[key] for key in at}
  return out


def record(sequence):
  kinds, stages = sequence.kinds, functions(sequence.kinds)
  random, solvers = np.random.default_rng(7), {}
  x, starts, iterations = np.asarray(sequence.start, float), [], []
  previous = None
  for i in range(sequence.length):
    data = sequence.data(i, x)
    order = tuple(data['stage_kind'])
    solver = make_solver(kinds, stages, order, solvers)
    arguments = arrange(kinds, data)
    if previous is not None and i:
      nx, at, guess = kinds[0].nx, 0, np.array(arguments['x0'])
      for k, (state, control) in zip(order, previous[1:] + previous[-1:]):
        size = kinds[k].v.numel()
        guess[at:at + nx] = state
        if len(control) == size - nx:
          guess[at + nx:at + size] = control
        at += size
      arguments['x0'] = guess
    result = solver(**arguments)
    stats = solver.stats()
    assert stats['success'], (sequence.name, i, stats['return_status'])
    iterations.append(stats['iter_count'])
    starts.append([float(a) for a in x])
    flat, previous, at = np.asarray(result['x']).ravel(), [], 0
    for k in order:
      size, nx = kinds[k].v.numel(), kinds[0].nx
      previous.append((flat[at:at + nx], flat[at + nx:at + size]))
      at += size
    after = stages[order[0]](np.concatenate([x, previous[0][1]]))[2]
    x = np.asarray(after).ravel()
    for start in sequence.quaternions:
      x[start:start + 4] /= np.linalg.norm(x[start:start + 4])
    x = np.asarray(sequence.disturb(i, x, random), float)
  print(f'{sequence.name}: {len(starts)} states, {np.mean(iterations):.0f} '
        f'iterations on average, {max(iterations)} at most; ends at '
        f'{np.round(x[:3], 3)}', flush=True)
  return starts


def main():
  out = dict(mpc.recorded())
  for cls in mpc.SEQUENCES:
    if len(sys.argv) < 2 or cls.name in sys.argv[1:]:
      out[cls.name] = record(cls())
      lines = ',\n'.join(
          f'"{name}": [\n' + ',\n'.join(json.dumps(x) for x in states) + ']'
          for name, states in out.items())
      mpc.RECORDED.write_text('{' + lines + '}\n')


if __name__ == '__main__':
  main()
