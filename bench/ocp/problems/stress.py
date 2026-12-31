"""Problems meant to break solvers: degenerate, infeasible, badly scaled,
badly started and long ones."""

import casadi as ca
import numpy as np

from model import INF, Problem, goal
from problems import classics, robots

PI = np.pi


def _renamed(problem, name, **changes):
  problem.name, problem.family, problem.dev = name, 'stress', False
  problem.published, problem.published_horizon = None, 0
  for key, value in changes.items():
    setattr(problem, key, value)
  return problem


def redundant_terminal():
  # The same goal three times: as is, repeated, and as a combination.
  end = dict(
      terminal_constraint=lambda x, p: [
          x[0] - PI, x[1], x[0] - PI, x[0] - PI + 2 * x[1]],
      terminal_bounds=([0.0] * 4, [0.0] * 4))
  return robots.pendulum('pendulum_redundant', family='stress', end=end,
                         same_as='pendulum')


def redundant_path():
  # An equality on the controls, stated twice at every node.
  return Problem(
      'redundant_path', 'stress', 4, 3, 60, 3.0,
      lambda t, x, u, p: [x[2], x[3], u[0] + u[2], u[1] - u[2]],
      [0.0, 0.0, 0.0, 0.0],
      running_residuals=lambda t, x, u, p: [u[0], u[1], u[2]],
      path=lambda t, x, u, p: [
          u[0] + u[1] + u[2] - 0.1 * ca.sin(x[0]),
          2 * (u[0] + u[1] + u[2]) - 0.2 * ca.sin(x[0])],
      path_bounds=([0.0, 0.0], [0.0, 0.0]),
      **goal({0: 1.0, 1: -0.5, 2: 0.0, 3: 0.0}))


def state_equality():
  # A bead that must stay on a circle: a state-only equality at every node.
  # It has index 3, so the controls can only meet it two steps later.
  return Problem(
      'state_equality', 'stress', 4, 2, 60, 2.0,
      lambda t, x, u, p: [x[2], x[3], u[0], u[1]], [1.0, 0.0, 0.0, 0.0],
      running_residuals=lambda t, x, u, p: [u[0], u[1]],
      state_path=lambda t, x, p: [x[0]**2 + x[1]**2 - 1],
      state_path_bounds=([0.0], [0.0]),
      # The angle alone: x[0] follows from the circle.
      terminal_constraint=lambda x, p: [x[1] - 1.0, x[2]],
      terminal_bounds=([0.0, 0.0], [0.0, 0.0]),
      x_guess=lambda s: [np.cos(PI / 2 * s), np.sin(PI / 2 * s), 0.0, 0.0],
      scheme='euler')


def infeasible_short():
  # Too little time and torque to reach upright: the acceleration is at most
  # 2 + 9.81, which covers 1.5 rad in 0.5 s.
  return robots.pendulum('pendulum_infeasible', horizon=20, duration=0.5,
                         limit=2.0, family='stress', feasible=False)


def infeasible_conflict():
  end = dict(
      terminal_constraint=lambda x, p: [x[0] - PI, x[0] - 3.0, x[1]],
      terminal_bounds=([0.0] * 3, [0.0] * 3))
  return robots.pendulum('pendulum_conflict', family='stress', end=end,
                         feasible=False)


def infeasible_obstacle():
  # The goal is inside an obstacle.
  end = [2.0, 2.2, 0.0, 0.0]
  return robots.car_obstacles('car_infeasible', family='stress',
                              feasible=False, **goal(dict(enumerate(end))))


def bad_scaling():
  # The cart-pole with position in micrometres, force in kN, cost times 1e6.
  sx = np.array([1e6, 1.0, 1e6, 1.0])
  inner = robots.cartpole_ode(1.0, 0.3, 0.5)
  end = np.array([1.0, PI, 0.0, 0.0]) * sx
  return robots.cartpole(
      'cartpole_scaled', family='stress',
      ode=lambda t, x, u, p: ca.vertcat(*inner(t, x / sx, u * 1e3, p)) * sx,
      running_residuals=lambda t, x, u, p: [np.sqrt(2) * 1e6 * u[0]],
      **goal(dict(enumerate(end))),
      x_bounds=([-2e6, -INF, -INF, -INF], [2e6, INF, INF, INF]),
      u_bounds=(-0.02, 0.02), x_guess=lambda s: end * s)


def shuttle_feet():
  # The shuttle in plain feet and feet per second.
  base = classics.space_shuttle()
  s = np.array([1e5, 1, 1, 1e4, 1, 1])
  guess, d = base.x_guess, PI / 180
  return _renamed(
      base, 'shuttle_feet', ode=classics.shuttle_ode(1.0, 1.0),
      x0=list(np.array(base.x0) * s), x_guess=lambda t: guess(t) * s,
      x_bounds=tuple(np.array(b, float) * s for b in base.x_bounds),
      **goal({0: 0.8e5, 3: 0.25e4, 4: -5 * d}))


def poor_starts():
  out = []
  for seed in range(4):
    rng = np.random.default_rng(seed)
    noise, controls = rng.normal(size=(101, 4)), rng.normal(size=(101, 1))
    out.append(robots.cartpole(
        f'cartpole_random{seed}', family='stress', same_as='cartpole',
        x_guess=lambda s, a=noise: 3 * a[int(round(100 * s))],
        u_guess=lambda s, a=controls: 10 * a[int(round(100 * s))]))
  out.append(robots.cartpole('cartpole_zero', family='stress', same_as='cartpole',
                             x_guess=lambda s: [0.0] * 4))
  # Straight through the middle of an obstacle.
  out.append(robots.car_obstacles(
      'car_through', family='stress', same_as='car_obstacles',
      x_guess=lambda s: [4 * s, 4.4 * s if s < 0.5 else 4 * s, 0.0, 0.0]))
  return out


def long_horizons():
  # The same swing-up on ever finer grids, and one that lasts longer.
  out = [robots.pendulum(f'pendulum_n{n}', horizon=n, family='long')
         for n in (500, 2000, 8000)]
  for n in (1000, 5000):
    vdp = classics.vanderpol()
    out.append(_renamed(vdp, f'vanderpol_long{n}', horizon=n, duration=n / 50.0,
                        family='long', u_bounds=(-0.75, 0.75)))
  out.append(hypersensitive(100.0, 1000))
  out.append(hypersensitive(1000.0, 5000))
  out.append(robots.spheres3d('spheres3d_n600', horizon=600, family='long'))
  return out


def hypersensitive(duration, horizon):
  # Rao's problem: boundary layers at both ends, unstable in between.
  return Problem(
      f'hypersensitive_t{int(duration)}', 'long', 1, 1, horizon, duration,
      lambda t, x, u, p: [-x[0]**3 + u[0]], [1.5],
      running_residuals=lambda t, x, u, p: [x[0], u[0]], **goal({0: 1.0}),
      x_guess=lambda s: [1.5 - 0.5 * s])


ALL = [
    redundant_terminal, redundant_path, state_equality, infeasible_short,
    infeasible_conflict, infeasible_obstacle, bad_scaling, shuttle_feet,
    poor_starts, long_horizons]
