"""Existing problems without their inequalities, for methods that take none, such
as plain DDP. Dynamics, the initial state and equalities stay.

Only problems whose cost holds every state and control in place without limits
are here. IPOPT solves the same reduced problems for reference.
"""

import dataclasses

from problems import robots

NAMES = ('pendulum', 'cartpole', 'cartpole_weak', 'acrobot', 'acrobot_torque',
         'quadpendulum', 'quadrotor2d_obstacles', 'car_obstacles', 'parking',
         'arm6', 'arm6_t00', 'arm6_t03', 'arm6_t06', 'arm6_t09')


def _equalities(function, bounds):
  """The rows of a constraint whose two bounds agree."""
  if function is None:
    return None, ((), ())
  rows = [i for i, (a, b) in enumerate(zip(*bounds)) if a == b]
  if not rows:
    return None, ((), ())

  def kept(*args):
    values = function(*args)
    return [values[i] for i in rows]
  return kept, tuple([side[i] for i in rows] for side in bounds)


def relax(problem):
  changes = {}
  for name, bounds in (('path', 'path_bounds'),
                       ('state_path', 'state_path_bounds'),
                       ('terminal_constraint', 'terminal_bounds')):
    changes[name], changes[bounds] = _equalities(getattr(problem, name),
                                                 getattr(problem, bounds))
  return dataclasses.replace(
      problem, name=problem.name + '_free', family='free', dev=False,
      x_bounds=None, u_bounds=None, p_bounds=None, free_bounds=None,
      published=None, published_horizon=0, same_as='', **changes)


def relaxed_problems():
  """Every problem of NAMES, relaxed, in one list."""
  out = []
  for make in robots.ALL:
    made = make()
    out += [relax(p) for p in (made if isinstance(made, list) else [made])
            if p.name in NAMES]
  assert len(out) == len(NAMES), [p.name for p in out]
  return out


ALL = [relaxed_problems]
