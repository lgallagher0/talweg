"""Exports control problems to C and compiles them.

  python bench/ocp/export.py [<suite>|<family>|<id>,<id>...] [--jobs 2]

Each problem becomes ~/.cache/talweg/ocp/<id>/problem.{c,dylib}. Unchanged
problems are not recompiled. Members of a sequence, `<id>@<number>`, share the
library of <id>. `index.txt` there lists id, family, dev flag,
expected feasibility and library path, tab separated.
"""

import argparse
import concurrent.futures
import hashlib
import math
import os
import pathlib
import platform
import subprocess
import sys
import time

import casadi as ca

import model
import registry

HERE = pathlib.Path(__file__).resolve().parent
CACHE = pathlib.Path(
    os.environ.get('TALWEG_CACHE', pathlib.Path.home() / '.cache/talweg'))
OUT = CACHE / 'ocp'
SUFFIX = 'dylib' if platform.system() == 'Darwin' else 'so'


def problem_dir(entry_id):
  return OUT / entry_id


def library(entry_id):
  return problem_dir(entry_id) / f'problem.{SUFFIX}'


def _number(a):
  if math.isinf(a):
    return 'HUGE_VAL' if a > 0 else '-HUGE_VAL'
  return repr(float(a))


def _array(ctype, name, values):
  body = ', '.join(_number(v) if ctype == 'double' else str(int(v))
                   for v in values) or '0'
  return f'static const {ctype} {name}[] = {{{body}}};\n'


_INTEGERS = ('stage_kind', 'initial_free')
_FIELDS = (
    'stage_kind', 'x_lower', 'x_upper', 'u_lower', 'u_upper', 'c_lower',
    'c_upper', 'p_lower', 'p_upper', 'initial_state', 'initial_free', 'x_guess',
    'u_guess', 'p_guess')


def generate(entry):
  problem = entry.problem
  if isinstance(problem, model.Staged):
    built = problem.build()
    kinds, instances = built.kinds, built.instances
    assert len(instances) == problem.num_instances, problem.name
  else:
    tr = model.transcribe(problem, entry.scheme)
    kinds, data = [tr.run, tr.term], model.bounds_and_guess(tr)
    instances = [dict(stage_kind=[0] * problem.horizon + [1],
                      initial_free=data.pop('initial_free'), **data)]
  gen = ca.CodeGenerator('problem', {'with_header': False, 'main': False})
  for kind in kinds:
    for f in model.stage_functions(kind, problem.np).values():
      gen.add(f)
  text = gen.dump() + '\n#include <math.h>\n#include "problem_data.h"\n\n'
  names = ', '.join(f'"{k.name}"' for k in kinds)
  text += f'static const char* const kind_names[] = {{{names}}};\n'
  sizes = dict(
      num_states=[k.nx for k in kinds], num_controls=[k.nu for k in kinds],
      num_residuals=[k.residuals.numel() for k in kinds],
      num_constraints=[k.num_constraints for k in kinds],
      has_cost=[k.cost is not None for k in kinds])
  for name, values in sizes.items():
    text += _array('int', name, values)
  written, structs = {}, []
  for i, data in enumerate(instances):
    names = {}
    for field, values in data.items():
      kind = 'int' if field in _INTEGERS else 'double'
      line = _array(kind, '@', values)
      if line not in written or i == 0:  # Instances share most arrays.
        written[line] = f'{field}_{i}' if i else field
        text += line.replace('@', written[line])
      names[field] = written[line]
    structs.append(
        f'{{\n    "{entry.id}", {len(data["stage_kind"]) - 1}, {problem.np}, '
        f'{len(kinds)},\n    ' + ',\n    '.join(
            ['kind_names', *sizes, *(names[f] for f in _FIELDS)]) + '}')
  text += '\nCASADI_SYMBOL_EXPORT const OcpProblemData ocp_problem_data'
  text += (' = ' + structs[0] if len(structs) == 1 else
           '[] = {' + ',\n'.join(structs) + '}') + ';\n'
  if len(structs) > 1:
    text += ('CASADI_SYMBOL_EXPORT const int ocp_num_instances = '
             f'{len(structs)};\n')
  quaternions = getattr(problem, 'quaternions', ())
  if quaternions:
    text += ('CASADI_SYMBOL_EXPORT const int ocp_num_quaternions = '
             f'{len(quaternions)};\nCASADI_SYMBOL_EXPORT ')
    text += _array('int', 'ocp_quaternions', quaternions).removeprefix('static ')
  return text


def compile_c(entry_id, text):
  folder = problem_dir(entry_id)
  folder.mkdir(parents=True, exist_ok=True)
  header = (HERE / 'problem_data.h').read_text()
  # -O3 gains nothing on straight-line code and is slow on large functions.
  flags = ['-O2', '-fPIC', '-shared', '-w', '-ffp-contract=off']
  digest = hashlib.sha256(
      (text + header + ' '.join(flags)).encode()).hexdigest()
  stamp = folder / 'stamp'
  if library(entry_id).exists() and stamp.exists() and (
      stamp.read_text() == digest):
    return 0.0
  start = time.time()
  (folder / 'problem.c').write_text(text)
  # Replace atomically: other processes may have the library loaded.
  temp = folder / f'problem.{os.getpid()}.tmp'
  subprocess.run(['cc', *flags, f'-I{HERE}', str(folder / 'problem.c'), '-o',
                  str(temp), '-lm'], check=True)
  temp.replace(library(entry_id))
  stamp.write_text(digest)
  return time.time() - start


def export(entry_id):
  entry = registry.libraries()[entry_id]
  start = time.time()
  text = generate(entry)
  made = time.time() - start
  return made, compile_c(entry_id, text), len(text)


def stamp_instances():
  """The harness looks for a stamp in the folder of each id."""
  for e in registry.entries().values():
    stamp = problem_dir(e.library) / 'stamp'
    if e.library != e.id and stamp.exists():
      problem_dir(e.id).mkdir(parents=True, exist_ok=True)
      (problem_dir(e.id) / 'stamp').write_text(stamp.read_text() + e.id)


def write_index():
  OUT.mkdir(parents=True, exist_ok=True)
  lines = []
  for e in registry.entries().values():
    if library(e.library).exists():
      lines.append('\t'.join([
          e.id, e.problem.family, 'dev' if e.dev else '-',
          'feasible' if e.problem.feasible else 'infeasible',
          str(library(e.library))]))
  temp = OUT / f'index.{os.getpid()}.tmp'
  temp.write_text('\n'.join(lines) + '\n')
  temp.replace(OUT / 'index.txt')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('select', nargs='?', default='dev')
  parser.add_argument('--jobs', type=int, default=2)
  parser.add_argument('-v', '--verbose', action='store_true')
  args = parser.parse_args()
  # Instances of one sequence share a library, which its first one makes.
  ids, failed = {}, 0
  for e in registry.select(args.select):
    ids.setdefault(e.library, None)
  start = time.time()
  with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
    futures = {pool.submit(export, i): i for i in ids}
    for future in concurrent.futures.as_completed(futures):
      try:
        made, built, size = future.result()
        if args.verbose:
          print(f'{futures[future]:32s} generate {made:5.1f}s  compile {built:5.1f}s  '
                f'{size / 1e6:6.2f} MB')
      except Exception as error:  # pylint: disable=broad-except
        failed += 1
        print(f'{futures[future]}: {error}', file=sys.stderr)
  stamp_instances()
  write_index()
  print(f'{len(ids) - failed} of {len(ids)} problems ready in '
        f'{OUT} ({time.time() - start:.0f}s)')
  return failed > 0


if __name__ == '__main__':
  sys.exit(main())
