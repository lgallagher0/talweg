"""Classic control problems, reimplemented from the definitions in
control-toolbox/OptimalControlProblems.jl (MIT licence, Olivier Cots et al.).

`published` is that library's reference objective for its JuMP model on a
trapezoidal grid. Ours are solved on other grids, so `check_definitions.py`
repeats the trapezoidal grid to confirm the definitions agree.
"""

import casadi as ca
import numpy as np

from model import INF, Problem, goal

SOURCE = 'OptimalControlProblems.jl'
SQRT2 = np.sqrt(2.0)
PI = np.pi


def _lerp(a, b):
  a, b = np.asarray(a, float), np.asarray(b, float)
  return lambda s: a + s * (b - a)


def _const(*values):
  return lambda s: list(values)


def _tf(p):
  return p[0]


def balanced_field():
  m, g, rho, area = 79015.8, 9.80665, 1.225, 124.7
  cd0, aspect, e, cl0, cl_max = 0.03, 9.45, 0.801, 0.5, 2.0
  h_w, b, a_max, thrust = 1.0, 35.7 / 2, 0.1745, 120102.0
  k_nom = 1 / (PI * aspect * e)

  def ode(t, x, u, p):
    v, h, gam, a = x[1], x[2], x[3], u[0]
    q = 0.5 * rho * v**2
    cl = cl0 + a / a_max * (cl_max - cl0)
    # The published model has |h + h_w|; h >= 0 keeps the argument positive.
    ground = 33 * ((h + h_w) / b)**1.5
    drag = q * area * (cd0 + k_nom * ground / (1 + ground) * cl**2)
    lift = q * area * cl
    return [
        v * ca.cos(gam), (thrust * ca.cos(a) - drag) / m - g * ca.sin(gam),
        v * ca.sin(gam),
        (thrust * ca.sin(a) + lift) / (m * v) - g * ca.cos(gam) / v]

  return Problem(
      'balanced_field', 'classics', 4, 1, 200, _tf, ode,
      [600.0, 70.0, 0.0, 0.0], np=1, terminal=lambda x, p: x[0],
      **goal({2: 10.668, 3: 0.0873}),
      x_bounds=([-INF, 1.0, 0.0, -INF], [INF] * 4), u_bounds=(0.0, 0.2618),
      p_bounds=(0.1, INF), x_guess=_const(600.0, 80.0, 5.334, 0.0873),
      u_guess=_const(0.1), p_guess=[10.0], published=771.0114004839028,
      published_horizon=200, source=SOURCE)


def beam():
  return Problem(
      'beam', 'classics', 2, 1, 100, 1.0, lambda t, x, u, p: [x[1], u[0]],
      [0.0, 1.0], running_residuals=lambda t, x, u, p: [SQRT2 * u[0]],
      **goal({0: 0.0, 1: -1.0}), x_bounds=([0.0, -INF], [0.1, INF]),
      x_guess=_const(0.05, 0.1), u_guess=_const(0.1),
      published=8.889282231873592, published_horizon=500, source=SOURCE)


def bioreactor():
  beta, c, gamma, ks, mu2m, mubar, r = 1.0, 2.0, 1.0, 0.05, 0.1, 1.0, 0.005

  def growth(s):
    return mu2m * s / (s + ks)

  def ode(t, x, u, p):
    y, s, b = x[0], x[1], x[2]
    days = t / 10
    light = ca.fmax(0, ca.sin((days - ca.floor(days)) * 2 * PI))**2 * mubar
    mu2 = growth(s)
    return [
        light * y / (1 + y) - (r + u[0]) * y,
        -mu2 * b + u[0] * beta * (gamma * y - s), (mu2 - u[0] * beta) * b]

  return Problem(
      'bioreactor', 'classics', 3, 1, 600, 200.0, ode, [0.15, 2.75, 1.75],
      running=lambda t, x, u, p: -growth(x[1]) * x[2] / (beta + c),
      x_bounds=([0.0, 0.0, 0.001], [INF] * 3), u_bounds=(0.0, 1.0),
      free=(0, 1, 2), free_bounds=([0.05, 0.5, 0.5], [0.25, 5.0, 3.0]),
      x_guess=_const(50, 50, 50), u_guess=_const(0.5),
      # With RK4 on this grid neither IPOPT nor FATROP finds a feasible point.
      scheme='lifted_midpoint',
      published=-12.929690242620516, published_horizon=600, source=SOURCE,
      notes='Published solvers disagree: -12.92545 is another local solution.')


def brachistochrone():
  g = 9.80665
  return Problem(
      'brachistochrone', 'classics', 3, 1, 100, _tf,
      lambda t, x, u, p: [
          x[2] * ca.sin(u[0]), -x[2] * ca.cos(u[0]), g * ca.cos(u[0])],
      [0.0, 10.0, 0.0], np=1, terminal=lambda x, p: p[0],
      **goal({0: 10.0, 1: 5.0}), u_bounds=(-1.57, 1.57), p_bounds=(0.1, 20.0),
      x_guess=_lerp([0, 10, 0], [10, 5, 10]), u_guess=_const(1.57),
      p_guess=[2.0], dev=True, published=1.802932061276909,
      published_horizon=500, source=SOURCE)


def bryson_denham():
  return Problem(
      'bryson_denham', 'classics', 2, 1, 100, 1.0,
      lambda t, x, u, p: [x[1], u[0]], [0.0, 1.0],
      running_residuals=lambda t, x, u, p: [u[0]], **goal({0: 0.0, 1: -1.0}),
      x_bounds=([-INF, -INF], [1 / 9, INF]), x_guess=_const(0, 0), dev=True,
      published=4.000143422061432, published_horizon=500, source=SOURCE)


def cart_pendulum():
  g, length, m, cart = 9.81, 1.0, 1.0, 0.5
  inertia = m * length**2 / 12

  # As published: the second parameter is a free cart acceleration that the
  # model uses inside the pendulum forces.
  def ode(t, x, u, p):
    th, om, acc = x[2], x[3], p[1]

    def alpha(a):
      return (0.5 * length * m * (-a * ca.cos(th) - g * ca.sin(th))
              / (inertia + 0.25 * m * length**2))
    cog = -length * om * ca.sin(th) + length / 2 * ca.cos(th) * alpha(acc) + acc
    residual = -m * cog + u[0] - cart * acc
    vdot = -(residual - cart * acc) / cart
    return [x[1], vdot, om, alpha(vdot)]

  return Problem(
      'cart_pendulum', 'classics', 4, 1, 200, _tf, ode, [0.0, 0.0, 0.0, 0.0],
      np=2, terminal=lambda x, p: p[0], **goal({2: PI, 3: 0.0}),
      x_bounds=([-1, -2, -INF, -INF], [1, 2, INF, INF]), u_bounds=(-5, 5),
      p_bounds=([0.1, -INF], [INF, INF]), free=(1,),
      x_guess=_const(0.1, 0.1, 0.1, 0.1), u_guess=_const(0.1),
      p_guess=[1.0, 0.1], published=1.7439667940820989, published_horizon=500,
      source=SOURCE)


def chain():
  a, b = 1.0, 3.0

  def guess(s):
    u = 8 * (s - 0.25)
    x1 = 8 * s * (0.5 * s - 0.25) + a
    return [x1, x1 * u, u]

  return Problem(
      'chain', 'classics', 3, 1, 100, 1.0,
      lambda t, x, u, p: [
          u[0], x[0] * ca.sqrt(1 + u[0]**2), ca.sqrt(1 + u[0]**2)],
      [a, 0.0, 0.0], terminal=lambda x, p: x[1], **goal({0: b, 2: 4.0}),
      x_guess=guess, u_guess=lambda s: [8 * (s - 0.25)], dev=True,
      published=5.068577790026834, published_horizon=500, source=SOURCE)


def dielectrophoretic_particle():
  return Problem(
      'dielectrophoretic_particle', 'classics', 2, 1, 200, _tf,
      lambda t, x, u, p: [x[1] * u[0] - 0.75 * u[0]**2, -x[1] + u[0]],
      [1.0, 0.0], np=1, terminal=lambda x, p: p[0], **goal({0: 2.0}),
      u_bounds=(-1, 1), p_bounds=(0.1, INF), x_guess=_const(1, 0.5),
      u_guess=_const(0.5), p_guess=[8.0], published=7.811324025977033,
      published_horizon=500, source=SOURCE)


def double_oscillator():
  m1, m2, c, k1, k2 = 100.0, 2.0, 0.5, 100.0, 3.0
  tf = 2 * PI
  return Problem(
      'double_oscillator', 'classics', 4, 1, 100, tf,
      lambda t, x, u, p: [
          x[2], x[3],
          -(k1 + k2) / m1 * x[0] + k2 / m1 * x[1] + ca.sin(t * 2 * PI / tf) / m1,
          k2 / m2 * x[0] - k2 / m2 * x[1] - c * (1 - u[0]) / m2 * x[3]],
      [0.0, 0.0, 0.1, 0.1],
      running_residuals=lambda t, x, u, p: [x[0], x[1], u[0]],
      u_bounds=(-1, 1), free=(2, 3), x_guess=_const(0.1, 0.1, 0.1, 0.1),
      u_guess=_const(0.1), dev=True, published=0.0009109230332461976,
      published_horizon=500, source=SOURCE)


def ducted_fan():
  r, inertia, m, mg, mu = 0.2, 0.05, 2.2, 4.0, 1000.0
  return Problem(
      'ducted_fan', 'classics', 6, 2, 125, _tf,
      lambda t, x, u, p: [
          x[1], (u[0] * ca.cos(x[4]) - u[1] * ca.sin(x[4])) / m,
          x[3], (-mg + u[0] * ca.sin(x[4]) + u[1] * ca.cos(x[4])) / m,
          x[5], r * u[0] / inertia],
      [0.0] * 6, np=1,
      running=lambda t, x, u, p: (2 * u[0]**2 + u[1]**2) / p[0],
      terminal=lambda x, p: mu * p[0],
      **goal({0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}),
      x_bounds=([-INF] * 4 + [-PI / 6, -INF], [INF] * 4 + [PI / 6, INF]),
      u_bounds=([-5, 0], [5, 17]), p_bounds=(0.1, INF),
      x_guess=_const(0.1, 0.1, -0.1, 0.1, 0.1, 0.1), u_guess=_const(0.1, 1),
      p_guess=[1.5], published=1831.8278581693805, published_horizon=250,
      source=SOURCE)


def electric_vehicle():
  def road(x):
    return 3 + 0.4 * x - x**2 + 0.1 * x**3
  return Problem(
      'electric_vehicle', 'classics', 2, 1, 200, 1.0,
      lambda t, x, u, p: [x[1], u[0] - 1e-3 * x[1]**2 - 0.1 - road(x[0])],
      [0.0, 0.0], running=lambda t, x, u, p: u[0] * x[1] + u[0]**2,
      **goal({0: 10.0, 1: 0.0}), x_guess=_const(0.1, 0.1),
      u_guess=_const(0.1), published=1228.5992844813138,
      published_horizon=500, source=SOURCE)


def glider():
  uc, r0, m, g, c0, c1, area, rho = (
      2.5, 100.0, 100.0, 9.81, 0.034, 0.069662, 14.0, 1.13)

  def ode(t, x, u, p):
    r = (x[0] / r0 - 2.5)**2
    w = x[3] - uc * (1 - r) * ca.exp(-r)
    v2 = x[2]**2 + w**2
    v = ca.sqrt(v2)
    drag = 0.5 * (c0 + c1 * u[0]**2) * rho * area * v2
    lift = 0.5 * u[0] * rho * area * v2
    return [
        x[2], x[3], -(lift * w + drag * x[2]) / (m * v),
        (lift * x[2] - drag * w) / (m * v) - g]

  start = [0.0, 1000.0, 13.23, -1.288]
  return Problem(
      'glider', 'classics', 4, 1, 250, _tf, ode, start, np=1,
      terminal=lambda x, p: -x[0], **goal({1: 900.0, 2: 13.23, 3: -1.288}),
      x_bounds=([0, -INF, 0, -INF], [INF] * 4), u_bounds=(0.0, 1.4),
      p_bounds=(0.0, INF), x_guess=_lerp(start, [1248, 900, 13.23, -1.288]),
      u_guess=_const(1.0), p_guess=[100.0], published=-1247.978429896315,
      published_horizon=500, source=SOURCE)


def insurance():
  gamma, lam, h0, w, s, alpha, tf = 0.2, 0.25, 1.5, 1.0, 10.0, 4.0, 10.0

  def density(t):
    return lam * ca.exp(-lam * t) + ca.exp(-lam * tf) / tf

  def ode(t, x, u, p):
    root = x[1]**(alpha / 2)
    slope = alpha / 2 * x[1]**(alpha / 2 - 1) / (1 + root)**2
    return [(1 - gamma * t * slope / u[4]) * u[0], u[0], x[0] * density(t)]

  def path(t, x, u, p):
    root = x[1]**(alpha / 2)
    return [
        u[1] - (w - p[0] + x[0] - x[1]),
        u[2] - (h0 - gamma * t * (1 - root / (1 + root))),
        u[3] - (1 - ca.exp(-s * u[1]) + u[2]), u[4] - s * ca.exp(-s * u[1])]

  return Problem(
      'insurance', 'classics', 3, 5, 500, tf, ode, [0.0, 0.001, 0.0], np=1,
      running=lambda t, x, u, p: -u[3] * density(t), path=path,
      path_bounds=([0.0] * 4, [0.0] * 4),
      terminal_constraint=lambda x, p: [p[0] - x[2]],
      terminal_bounds=([0.0], [0.0]),
      x_bounds=([0, 0, -INF], [1.5, 1.5, INF]),
      u_bounds=([0, 0, 0, 0, 0.001], [25, INF, INF, INF, INF]),
      p_bounds=(0.0, INF), x_guess=_const(0.1, 0.1, 0.1),
      u_guess=_const(*[0.1] * 5), p_guess=[0.1],
      published=-2.059213403165573, published_horizon=500, source=SOURCE)


def jackson():
  k1, k2, k3 = 1.0, 10.0, 1.0

  def ode(t, x, u, p):
    f = u[0] * (k1 * x[0] - k2 * x[1])
    g = (1 - u[0]) * k3 * x[1]
    return [-f, f - g, g]

  return Problem(
      'jackson', 'classics', 3, 1, 100, 4.0, ode, [1.0, 0.0, 0.0],
      terminal=lambda x, p: -x[2], x_bounds=(0.0, 1.1), u_bounds=(0.0, 1.0),
      x_guess=_const(0.1, 0.1, 0.1), u_guess=_const(0.1), dev=True,
      published=-0.19182176704691628, published_horizon=500, source=SOURCE)


def moonlander():
  m, g, inertia, arm = 1.0, 9.81, 0.1, 1.0
  return Problem(
      'moonlander', 'classics', 6, 2, 200, _tf,
      lambda t, x, u, p: [
          x[2], x[3], -ca.sin(x[4]) * (u[0] + u[1]) / m,
          ca.cos(x[4]) * (u[0] + u[1]) / m - g, x[5],
          arm / 2 * (u[1] - u[0]) / inertia],
      [0.0] * 6, np=1, terminal=lambda x, p: p[0],
      **goal({0: 5.0, 1: 5.0, 2: 0.0, 3: 0.0}), u_bounds=(0.0, 2 * g),
      p_bounds=(0.1, 1.0), x_guess=_const(*[0.1] * 6), u_guess=_const(5, 5),
      p_guess=[0.5], published=0.9618109334441546, published_horizon=500,
      source=SOURCE)


def mountain_car():
  return Problem(
      'mountain_car', 'classics', 2, 1, 200, _tf,
      lambda t, x, u, p: [x[1], 0.001 * u[0] - 0.0025 * ca.cos(3 * x[0])],
      [-0.5, 0.0], np=1, terminal=lambda x, p: p[0],
      terminal_constraint=lambda x, p: [x[0] - 0.5, x[1]],
      terminal_bounds=([0.0, 0.0], [0.0, INF]),
      x_bounds=([-1.2, -0.07], [0.5, 0.07]), u_bounds=(-1, 1),
      p_bounds=(0.1, INF), x_guess=_const(-0.5, 0.0), p_guess=[110.0],
      published=102.3809951930234, published_horizon=200, source=SOURCE,
      notes='Published solvers disagree slightly: 102.381 and 102.398.')


def robbins():
  return Problem(
      'robbins', 'classics', 3, 1, 250, 10.0,
      lambda t, x, u, p: [x[1], x[2], u[0]], [1.0, -2.0, 0.0],
      running=lambda t, x, u, p: 3 * x[0] + 0.5 * u[0]**2,
      **goal({0: 0.0, 1: 0.0, 2: 0.0}), x_bounds=([0, -INF, -INF], [INF] * 3),
      x_guess=_const(0.1, 0.1, 0.1), u_guess=_const(0.1),
      published=19.466633328418318, published_horizon=500, source=SOURCE)


def robot():
  length = 5.0

  def ode(t, x, u, p):
    i_phi = (length - x[0])**3 + x[0]**3
    i_theta = i_phi * (ca.sin(x[4])**2 + 1e-9)
    return [
        x[1], u[0] / length, x[3], 3 * u[1] / i_theta, x[5], 3 * u[2] / i_phi]

  start = [4.5, 0.0, 0.0, 0.0, PI / 4, 0.0]
  end = [4.5, 0.0, 2 * PI / 3, 0.0, PI / 4, 0.0]
  return Problem(
      'robot', 'classics', 6, 3, 125, _tf, ode, start, np=1,
      terminal=lambda x, p: p[0], **goal(dict(enumerate(end))),
      x_bounds=([0, -INF, -PI, -INF, 0, -INF], [length, INF, PI, INF, PI, INF]),
      u_bounds=(-1, 1), p_bounds=(0.1, INF), x_guess=_lerp(start, end),
      p_guess=[9.1], published=9.141126989371823, published_horizon=250,
      source=SOURCE)


def rocket():
  def ode(t, x, u, p):
    h, v, m = x[0], x[1], x[2]
    drag = 310 * v**2 * ca.exp(-500 * (h - 1))
    return [v, (u[0] - drag - m / h**2) / m, -u[0] / 0.5]
  return Problem(
      'rocket', 'classics', 3, 1, 200, _tf, ode, [1.0, 0.0, 1.0], np=1,
      terminal=lambda x, p: -x[0], **goal({2: 0.6}),
      x_bounds=([1.0, 0.0, 0.6], [INF, INF, 1.0]), u_bounds=(0.0, 3.5),
      p_bounds=(0.0, INF), x_guess=lambda s: [1.0, s * (1 - s), 1 - 0.4 * s],
      u_guess=_const(1.75), p_guess=[1.0], published=-1.012834984035827,
      published_horizon=500, source=SOURCE)


def shuttle_ode(scale_h=1e5, scale_v=1e4):
  rho0, hr, re, mu, area = 0.002378, 23800.0, 20902900.0, 0.14076539e17, 2690.0
  a0, a1, b0, b1, b2 = -0.20704, 0.029244, 0.07854, -0.61592e-2, 0.621408e-3
  m = 203000.0 / 32.174

  def ode(t, x, u, p):
    h, v = x[0] * scale_h, x[3] * scale_v
    th, gam, psi, beta = x[2], x[4], x[5], u[1]
    deg = u[0] * 180 / PI
    q = 0.5 * area * rho0 * ca.exp(-h / hr) * v**2
    drag, lift = (b0 + b1 * deg + b2 * deg**2) * q, (a0 + a1 * deg) * q
    r = re + h
    g = mu / r**2
    return [
        v * ca.sin(gam) / scale_h,
        v / r * ca.cos(gam) * ca.sin(psi) / ca.cos(th),
        v / r * ca.cos(gam) * ca.cos(psi),
        (-drag / m - g * ca.sin(gam)) / scale_v,
        lift / (m * v) * ca.cos(beta) + ca.cos(gam) * (v / r - g / v),
        lift * ca.sin(beta) / (m * v * ca.cos(gam))
        + v / (r * ca.cos(th)) * ca.cos(gam) * ca.sin(psi) * ca.sin(th)]
  return ode


def space_shuttle():
  d = PI / 180
  start = [2.6, 0.0, 0.0, 2.56, -d, 90 * d]
  return Problem(
      'space_shuttle', 'classics', 6, 2, 250, _tf, shuttle_ode(), start, np=1,
      terminal=lambda x, p: -x[2], **goal({0: 0.8, 3: 0.25, 4: -5 * d}),
      x_bounds=([0, -2 * PI, -89 * d, 1e-4, -89 * d, -2 * PI],
                [INF, 2 * PI, 89 * d, INF, 89 * d, 2 * PI]),
      u_bounds=([-90 * d, -89 * d], [90 * d, d]), p_bounds=(1500, 2500),
      x_guess=_lerp(start, [0.8, 0.0, 0.0, 0.25, -5 * d, 90 * d]),
      p_guess=[2000.0], published=-0.595875013350878, published_horizon=500,
      source=SOURCE)


def steering():
  return Problem(
      'steering', 'classics', 4, 1, 100, _tf,
      lambda t, x, u, p: [x[2], x[3], 100 * ca.cos(u[0]), 100 * ca.sin(u[0])],
      [0.0] * 4, np=1, terminal=lambda x, p: p[0],
      **goal({1: 5.0, 2: 45.0, 3: 0.0}), u_bounds=(-PI / 2, PI / 2),
      p_bounds=(0.0, INF), x_guess=lambda s: [0, 3 * s, 27 * s, 0],
      p_guess=[0.6], published=0.5545718610889452, published_horizon=500,
      source=SOURCE)


def vanderpol():
  return Problem(
      'vanderpol', 'classics', 2, 1, 100, 2.0,
      lambda t, x, u, p: [x[1], (1 - x[0]**2) * x[1] - x[0] + u[0]],
      [1.0, 0.0], running_residuals=lambda t, x, u, p: [x[0], x[1], u[0]],
      x_guess=_const(0.1, 0.1), u_guess=_const(0.1), dev=True,
      published=1.0478115516287514, published_horizon=500, source=SOURCE)


ALL = [
    balanced_field, beam, bioreactor, brachistochrone, bryson_denham,
    cart_pendulum, chain, dielectrophoretic_particle, double_oscillator,
    ducted_fan, electric_vehicle, glider, insurance, jackson, moonlander,
    mountain_car, robbins, robot, rocket, space_shuttle, steering, vanderpol]
