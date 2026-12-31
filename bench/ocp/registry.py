"""Every control problem, by id. An id is `name` or `name-scheme`."""

import dataclasses
import hashlib

from problems import (
    classics, collision, contact, mpc, proxddp, relaxed, retarget, robots, stress,
    whole_body)


def problems():
  out = {}
  for module in (classics, robots, stress, whole_body, mpc,
                 relaxed, collision, contact, retarget, proxddp):
    for make in module.ALL:
      made = make()
      for problem in made if isinstance(made, list) else [made]:
        assert problem.name not in out, problem.name
        out[problem.name] = problem
  return out


# Problems also exported with other transcriptions.
SCHEME_VARIANTS = {
    'pendulum': ('euler', 'implicit_midpoint', 'lifted_midpoint'),
    'cartpole': ('implicit_midpoint', 'lifted_midpoint'),
    'vanderpol': ('euler', 'implicit_midpoint', 'lifted_midpoint'),
    'brachistochrone': ('implicit_midpoint', 'lifted_midpoint'),
    'car_obstacles': ('implicit_midpoint', 'lifted_midpoint'),
    'arm6': ('rk4',),
}


# Large problems. They are left out of `dev`, `all`, `tune` and `holdout`, which
# must stay quick.
LARGE = ('quadrotor', 'quadruped', 'humanoid', 'mpc')
# Also left out of all of these: copies without inequalities.
FREE = 'free'
# Like the problems that Aligator's authors compare solvers on: the suites
# proxddp, proxddp_tune and proxddp_holdout.
PROXDDP = 'proxddp'
# And problems that are hard by nature: the suites hard, hard_tune and
# hard_holdout. Whole systems are split by the rule in libraries(), decided
# before any solver ran on them. A robot or model that an older problem uses
# keeps its half; the hash decides for the others.
HARD = ('collision', 'contact', 'retarget')
# Every solver solved these from every start (FATROP was tried from one), so they are not hard and are in no
# suite. The family `contact` still has them.
SOLVED = ('push_box_relaxed', 'cart_transport_relaxed')


# Problems about the same physical system, by the start of their names. All
# others are systems of their own.
SYSTEMS = {
    'pendulum': 'pendulum', 'cartpole': 'cartpole', 'acrobot': 'acrobot',
    'quadpendulum': 'quadpendulum', 'car_': 'car', 'spheres3d': 'spheres3d',
    'arm6': 'ur5', 'arm7': 'iiwa', 'vanderpol': 'vanderpol',
    'hypersensitive': 'hypersensitive', 'shuttle_feet': 'space_shuttle',
    'quadrotor3d': 'quadrotor3d', 'go2': 'go2', 'anymal': 'anymal', 'g1': 'g1',
    'mpc_arm6': 'ur5', 'mpc_quadrotor': 'quadrotor3d', 'mpc_go2': 'go2',
    'arm_shelf': 'panda', 'arms_cross': 'ur5', 'push_box': 'push_box',
    'push_t': 'push_t', 'cart_transport': 'cart_transport',
    'hopper': 'hopper', 'ur5': 'ur5', 'ur10': 'ur10', 'solo': 'solo12',
}
# These split by hand, so that each kind of robot is both tuned on and held out
# where there are two of it.
HOLDOUT_SYSTEMS = ('iiwa', 'anymal', 'ur10')
TUNE_SYSTEMS = ('quadrotor3d', 'go2', 'g1', 'solo12')


def system(name):
  for start, value in SYSTEMS.items():
    if name.startswith(start):
      return value
  return name


@dataclasses.dataclass
class Entry:
  id: str
  problem: object
  scheme: str
  dev: bool
  half: str = ''  # 'tune' or 'holdout'. Never tune on the second.
  library: str = ''  # The id whose library holds it: itself, but for sequences.

  @property
  def system(self):
    return system(self.problem.name)


def libraries():
  """One entry per exported library. Sequences are not expanded."""
  out = {}
  for name, problem in problems().items():
    out[name] = Entry(name, problem, problem.scheme, problem.dev)
    for scheme in SCHEME_VARIANTS.get(name, ()):
      key = f'{name}-{scheme}'
      out[key] = Entry(key, problem, scheme, False)
  # Whole systems are held out, since variants of one resemble each other. As
  # for NLPs a hash decides, except for systems of the development set, which
  # are for tuning, and those split by hand.
  tuned = {e.system for e in out.values() if e.dev} | set(TUNE_SYSTEMS)
  for e in out.values():
    digest = hashlib.sha256(e.system.encode()).digest()
    tune = e.system in tuned or (
        digest[0] % 2 == 0 and e.system not in HOLDOUT_SYSTEMS)
    e.half = 'tune' if tune else 'holdout'
    e.library = e.id
  return out


def entries():
  out = {}
  for key, entry in libraries().items():
    count = getattr(entry.problem, 'num_instances', 1)
    if count == 1:
      out[key] = entry
      continue
    for i in range(count):
      out[f'{key}@{i}'] = dataclasses.replace(entry, id=f'{key}@{i}')
  return out


def score(solved):
  """Share of problems solved, for {id: bool}, with equal weight for every
  family, then for every system in it, then for every variant of that."""
  every, families = entries(), {}
  for name, success in solved.items():
    e = every[name]
    families.setdefault(e.problem.family, {}).setdefault(
        e.system, []).append(success)
  mean = lambda values: sum(values) / len(values)
  return mean([mean([mean(variants) for variants in systems.values()])
               for systems in families.values()])


def select(spec):
  """Picks entries: a suite, a family, or a comma-separated id list. The id of a
  sequence stands for all its members. See ocp.py for the suites."""
  every = list(entries().values())
  quick = [e for e in every if e.problem.family not in (*LARGE, *HARD, FREE, PROXDDP)]
  robots_ = [e for e in every if e.problem.family in LARGE
             and e.problem.family != 'mpc']
  hard = [e for e in every if e.problem.family in HARD
          and e.library not in SOLVED]
  proxddp_ = [e for e in every if e.problem.family == PROXDDP]
  suites = {
      'proxddp_tune': [e for e in proxddp_ if e.half == 'tune'],
      'proxddp_holdout': [e for e in proxddp_ if e.half == 'holdout'],
      'hard': hard,
      'hard_tune': [e for e in hard if e.half == 'tune'],
      'hard_holdout': [e for e in hard if e.half == 'holdout'],
      'all': quick, 'dev': [e for e in quick if e.dev],
      'tune': [e for e in quick if e.half == 'tune'],
      'holdout': [e for e in quick if e.half == 'holdout'],
      'robots': robots_,
      'robots_tune': [e for e in robots_ if e.half == 'tune'],
      'robots_holdout': [e for e in robots_ if e.half == 'holdout'],
  }
  if spec in suites:
    return suites[spec]
  family = [e for e in every if e.problem.family == spec]
  if family:
    return family
  out = []
  for key in spec.split(','):
    found = [e for e in every if key in (e.id, e.library)]
    if not found:
      raise KeyError(key)
    out += found
  return out
