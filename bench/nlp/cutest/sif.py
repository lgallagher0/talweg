"""Reads and writes the parameter lines of SIF files.

A SIF file lists alternatives for each parameter, all but one commented out:

  *IE N                   10             $-PARAMETER
   IE N                   50             $-PARAMETER

sifdecoder's own -param option mishandles files with several parameters, so
this module rewrites the lines instead.
"""

import re

_PARAMETER = re.compile(
    r"^(\*?) ?\s*(IE|RE|IA|RA|IM|RM)\s+(\S+)\s+(\S+)\s+\$-PARAMETER", re.I)


def sif_name(name):
  """Maps a name from the published benchmark to its SIF name."""
  match = re.fullmatch(r"HS0*(\d+)(.*)", name.upper())
  return f"HS{match[1]}{match[2]}" if match else name.upper()


def read_parameters(text):
  """Returns ({name: documented values}, {name: active value})."""
  values, defaults = {}, {}
  for line in text.splitlines():
    match = _PARAMETER.match(line)
    if not match:
      continue
    star, _, name, value = match.groups()
    if value not in values.setdefault(name, []):
      values[name].append(value)
    if not star:
      defaults[name] = value  # The last active line wins, as in sifdecoder.
  return values, defaults


def set_parameters(text, parameters):
  """Returns `text` with exactly one active line for each given parameter."""
  written = set()
  lines = []
  for line in text.splitlines():
    match = _PARAMETER.match(line)
    if match and match[3] in parameters:
      name = match[3]
      if name in written:
        line = "*" + line.lstrip("*")
      else:
        written.add(name)
        line = f" {match[2]} {name:<10}{'':10}{parameters[name]:<12}"
    lines.append(line)
  missing = set(parameters) - written
  if missing:
    raise ValueError(f"No such SIF parameters: {sorted(missing)}")
  return "\n".join(lines) + "\n"
