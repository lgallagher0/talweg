"""Confirms that our classics are the published problems.

Solves each one on the published trapezoidal grid, with CasADi's own IPOPT, and
compares objectives. Uses only `Problem`: no exported C and no talweg.

  ~/.cache/talweg/venv/bin/python bench/ocp/check_definitions.py [name...]
"""

import sys

import casadi as ca
import numpy as np

import model
import registry


def solve_trapezoidal(pb, horizon):
  """Controls and constraints at every node; costs by the trapezoidal rule."""
  n, nx, nu = horizon, pb.nx, pb.nu
  k, x, u, p = (ca.SX.sym(*a) for a in (
      ('k',), ('x', nx), ('u', nu), ('p', pb.np)))
  h = pb.total_time(p) / n
  t = k * h
  vec = lambda items: model._vec(ca.SX, items)
  cost = ca.SX(0)
  if pb.running:
    cost += pb.running(t, x, u, p)
  if pb.running_residuals:
    cost += ca.sumsqr(vec(pb.running_residuals(t, x, u, p))) / 2
  path, lo, hi = [], [], []
  if pb.path:
    path.append(vec(pb.path(t, x, u, p)))
    lo, hi = lo + list(pb.path_bounds[0]), hi + list(pb.path_bounds[1])
  if pb.state_path:
    path.append(vec(pb.state_path(t, x, p)))
    lo += list(pb.state_path_bounds[0])
    hi += list(pb.state_path_bounds[1])
  node = ca.Function('node', [k, x, u, p], [
      h * vec(pb.ode(t, x, u, p)), h * cost, ca.vertcat(*path)])

  xs, us = ca.MX.sym('X', nx, n + 1), ca.MX.sym('U', nu, n + 1)
  ps = ca.MX.sym('P', pb.np)
  slopes, costs, paths = node.map(n + 1)(
      np.arange(n + 1)[None, :], xs, us, ca.repmat(ps, 1, n + 1))
  gaps = xs[:, 1:] - xs[:, :-1] - (slopes[:, 1:] + slopes[:, :-1]) / 2
  objective = ca.sum2(costs) - (costs[0] + costs[n]) / 2
  if pb.terminal:
    objective += pb.terminal(xs[:, n], ps)
  g, g_lo, g_hi = [ca.vec(gaps)], [0.0] * (nx * n), [0.0] * (nx * n)
  if lo:
    g.append(ca.vec(paths))
    g_lo, g_hi = g_lo + lo * (n + 1), g_hi + hi * (n + 1)
  if pb.terminal_constraint:
    g.append(ca.vertcat(*pb.terminal_constraint(xs[:, n], ps)))
    g_lo += list(pb.terminal_bounds[0])
    g_hi += list(pb.terminal_bounds[1])

  x_lo, x_hi = model._bounds(pb.x_bounds, nx)
  u_lo, u_hi = model._bounds(pb.u_bounds, nu)
  p_lo, p_hi = model._bounds(pb.p_bounds, pb.np)
  first_lo, first_hi = list(x_lo), list(x_hi)
  for i in range(nx):
    if i not in pb.free:
      first_lo[i] = first_hi[i] = float(pb.x0[i])
  if pb.free_bounds:
    for j, i in enumerate(pb.free):
      first_lo[i], first_hi[i] = pb.free_bounds[0][j], pb.free_bounds[1][j]
  guess_x = pb.x_guess or (lambda s: pb.x0)
  guess_u = pb.u_guess or (lambda s: [0.0] * nu)
  start = np.concatenate(
      [np.asarray(guess_x(i / n), float).ravel() for i in range(n + 1)]
      + [np.asarray(guess_u(i / n), float).ravel() for i in range(n + 1)]
      + [np.asarray(pb.p_guess, float)])
  solver = ca.nlpsol('solver', 'ipopt', {
      'x': ca.vertcat(ca.vec(xs), ca.vec(us), ps), 'f': objective,
      'g': ca.vertcat(*g)}, {
          'print_time': False, 'ipopt.print_level': 0, 'ipopt.sb': 'yes',
          'ipopt.max_iter': 1000})
  result = solver(
      x0=start, lbx=first_lo + x_lo * n + u_lo * (n + 1) + p_lo,
      ubx=first_hi + x_hi * n + u_hi * (n + 1) + p_hi, lbg=g_lo, ubg=g_hi)
  return float(result['f']), solver.stats()


def main():
  names, worst = sys.argv[1:], 0.0
  for name, pb in registry.problems().items():
    if pb.published is None or (names and name not in names):
      continue
    value, stats = solve_trapezoidal(pb, pb.published_horizon)
    error = abs(value - pb.published) / max(1.0, abs(pb.published))
    worst = max(worst, error)
    print(f'{name:28s} published {pb.published:<20.12g} ours {value:<20.12g} '
          f'error {error:.1e}  {stats["return_status"]} in '
          f'{stats["iter_count"]}', flush=True)
  print(f'largest relative error {worst:.1e}')


if __name__ == '__main__':
  main()
