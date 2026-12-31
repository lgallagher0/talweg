#!/usr/bin/env python3
"""Writes retarget.json, the references of problems/retarget.py, from solutions
of our own problems. Run it only if a reference is to change:

  tools/tw hold bench/ocp/record_retarget.py

Solves with IPOPT, and refuses an answer that the checker does not accept.
"""

import json
import os
import pathlib
import subprocess
import sys
import tempfile

VENV = pathlib.Path.home() / '.cache/talweg/venv/bin/python'
if sys.prefix == sys.base_prefix and VENV.exists():
  os.execv(VENV, [str(VENV), __file__, *sys.argv[1:]])

# pylint: disable=wrong-import-position
import casadi as ca
import numpy as np

import registry
import reintegrate
import rigid_body as rb
from problems import collision, whole_body

BENCH = pathlib.Path(__file__).resolve().parents[2] / 'build/release/bench'
FILE = pathlib.Path(__file__).resolve().parent / 'retarget.json'


def states(name):
  with tempfile.TemporaryDirectory() as folder:
    out = pathlib.Path(folder) / 'out'
    subprocess.run([BENCH / 'run_ocp_ipopt', name, out, '60', 'tol=1e-8'],
                   check=True)
    check = json.loads(subprocess.run(
        [BENCH / 'check_ocp_solution', name, out], check=True,
        capture_output=True).stdout)
    assert check['kkt_1e-6'], name
    entry = registry.entries()[name]
    return reintegrate.staged_states(
        entry.problem, int(name.partition('@')[2] or 0),
        np.asarray(reintegrate.read_vector(out, 'x')))[0]


def base_and_feet(robot, x):
  level = ca.DM([0, 0, 0, 1])
  turn = np.asarray(ca.DM(rb.rotation_error(ca.DM(x[3:7]), level))).ravel()
  feet = np.asarray(robot.foot_points(x[:robot.nq]))
  return [*x[:3], *turn, *feet.T.ravel()]


def hands(arms, x):
  sym = ca.SX.sym('x', len(x))
  f = ca.Function('f', [sym], [
      ca.vertcat(*(frames[arms.tool][1] for frames in arms.frames(sym)))])
  return np.asarray(f(x)).ravel()


def main():
  arms = collision.cross_scene()
  out = {
      'go2_jump': [base_and_feet(whole_body.go2(), x)
                   for x in states('go2_jump')],
      'arms_cross': [hands(arms, x) for x in states('arms_cross@0')]}
  rounded = {k: [[round(float(a), 6) for a in row] for row in rows]
             for k, rows in out.items()}
  FILE.write_text('{\n' + ',\n'.join(
      f'"{k}": [\n' + ',\n'.join(map(json.dumps, rows)) + ']'
      for k, rows in rounded.items()) + '}\n')


if __name__ == '__main__':
  main()
