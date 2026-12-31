"""Checks a solution against the continuous-time problem.

Integrates the original differential equation with the solution's controls, held
constant over each step, on a grid 20 times finer. Uses only the CasADi
definition: neither the exported C code nor talweg takes part.
"""

import casadi as ca
import numpy as np

SUBSTEPS = 20


def read_vector(path, key):
  with open(path, encoding='utf-8') as file:
    for line in file:
      if line.startswith(key + ' '):
        return np.array([float(a) for a in line.split()[2:]])
  raise ValueError(f'{path} has no {key}')


def split(problem, num_lifted, flat):
  """Returns states (N+1, nx), controls (N, nu) and parameters."""
  n, nx, nu = problem.horizon, problem.nx, problem.nu
  width = nx + nu + num_lifted
  body = flat[:n * width].reshape(n, width)
  last = flat[n * width:n * width + nx]
  return np.vstack([body[:, :nx], last]), body[:, nx:nx + nu], flat[
      n * width + nx:]


def _fine_step(problem):
  t, x = ca.SX.sym('t'), ca.SX.sym('x', problem.nx)
  u, p = ca.SX.sym('u', problem.nu), ca.SX.sym('p', problem.np)
  ode = ca.Function('ode', [t, x, u, p], [
      ca.vertcat(*rhs) if isinstance(rhs := problem.ode(t, x, u, p),
                                     (list, tuple)) else rhs])
  km, xm = ca.MX.sym('k'), ca.MX.sym('x', problem.nx)
  um, pm = ca.MX.sym('u', problem.nu), ca.MX.sym('p', problem.np)
  h = problem.total_time(pm) / problem.horizon / SUBSTEPS
  t0, state = km * SUBSTEPS * h, xm
  for i in range(SUBSTEPS):
    ti = t0 + i * h
    k1 = ode(ti, state, um, pm)
    k2 = ode(ti + h / 2, state + h / 2 * k1, um, pm)
    k3 = ode(ti + h / 2, state + h / 2 * k2, um, pm)
    k4 = ode(ti + h, state + h * k3, um, pm)
    state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
  return ca.Function('step', [km, xm, um, pm], [state])


def _split_staged(problem, instance, flat):
  """What was built, and lists of kinds, states and controls."""
  if problem.name not in _BUILT:
    built = problem.build()
    _BUILT[problem.name] = built, [
        _fine_staged_step(ode, built.dt) if ode else None for ode in built.ode]
  built, _ = _BUILT[problem.name]
  kinds = built.instances[instance]['stage_kind']
  states, controls, at = [], [], 0
  for kind in kinds:
    nx, nu = built.kinds[kind].nx, built.kinds[kind].nu
    states.append(flat[at:at + nx])
    controls.append(flat[at + nx:at + nx + nu])
    at += nx + nu
  return kinds, states, controls


def staged_states(problem, instance, flat):
  """All states, one per row, and the step length."""
  _, states, _ = _split_staged(problem, instance, flat)
  return np.array(states), _BUILT[problem.name][0].dt


def first_control(problem, instance, flat):
  return _split_staged(problem, instance, flat)[2][0]


def staged_errors(problem, instance, flat):
  """The same as errors(), for a model.Staged problem."""
  kinds, states, controls = _split_staged(problem, instance, flat)
  steps = _BUILT[problem.name][1]
  rolled, step_error, rollout_error = states[0], 0.0, 0.0
  for k in range(len(kinds) - 1):
    step, end = steps[kinds[k]], states[k + 1]
    scale = np.maximum(1.0, np.abs(end))
    single = np.asarray(step(states[k], controls[k])).ravel()
    rolled = np.asarray(step(rolled, controls[k])).ravel()
    step_error = np.fmax(step_error, np.max(np.abs(single - end) / scale))
    rollout_error = np.maximum(
        rollout_error, np.max(np.abs(rolled - end) / scale))
  return {key: float(e) if np.isfinite(e) else None for key, e in (
      ('step_error', step_error), ('rollout_error', rollout_error))}


_BUILT = {}


def _fine_staged_step(ode, dt):
  x, u = ca.MX.sym('x', ode.size1_in(0)), ca.MX.sym('u', ode.size1_in(1))
  h, state = dt / SUBSTEPS, x
  for _ in range(SUBSTEPS):
    k1 = ode(state, u)
    k2 = ode(state + h / 2 * k1, u)
    k3 = ode(state + h / 2 * k2, u)
    k4 = ode(state + h * k3, u)
    state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
  return ca.Function('step', [x, u], [state])


def errors(problem, num_lifted, flat):
  """Largest relative differences to the solution's states.

  step_error     Each step starts from the solution's own state.
  rollout_error  One simulation from the initial state. Large for unstable
                 systems, even when every step is accurate.
  """
  x, u, p = split(problem, num_lifted, flat)
  step = _fine_step(problem)
  n = problem.horizon
  grid = np.arange(n)[None, :]
  params = np.repeat(p[:, None], n, axis=1)
  scale = np.maximum(1.0, np.abs(x[1:]))
  ends = np.asarray(step.map(n)(grid, x[:-1].T, u.T, params)).T
  rolled = _roll(step, x[0], u, p)
  out = {}
  for name, states in (('step_error', ends), ('rollout_error', rolled)):
    error = np.max(np.abs(states - x[1:]) / scale)
    out[name] = float(error) if np.isfinite(error) else None
  return out


def _roll(step, x0, u, p):
  states, x = [], x0
  for k, control in enumerate(u):
    x = np.asarray(step(k, x, control, p)).ravel()
    states.append(x)
  return np.array(states)
