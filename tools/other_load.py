"""Finds processes that use the machine while something is being timed."""

import ctypes
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

LIMIT = 0.3  # Of one core, averaged between two looks.
PERIOD = 3.0  # Seconds between looks. One takes about 40 ms on a Mac.


def _mac_processes():
  """See processes(). Children's time is known for the user's own only."""
  libc = ctypes.CDLL(None)
  base = (ctypes.c_uint32 * 2)()
  libc.mach_timebase_info(base)
  tick = base[0] / base[1] * 1e-9
  listing = subprocess.run(["ps", "-Ao", "pid=,ppid=,time=,comm="], text=True,
                           capture_output=True).stdout
  found = {}
  for line in listing.splitlines():
    pid, parent, spent, name = line.split(None, 3)
    seconds = 0.0
    for part in spent.split(":"):
      seconds = 60 * seconds + float(part)
    # rusage_info_v1: the times of exited children are words 12 and 13.
    usage = (ctypes.c_uint64 * 64)()
    if libc.proc_pid_rusage(int(pid), 1, ctypes.byref(usage)) == 0:
      seconds += (usage[12] + usage[13]) * tick
    found[int(pid)] = int(parent), seconds, name
  return found


def _linux_processes():
  tick = 1.0 / os.sysconf("SC_CLK_TCK")
  found = {}
  for path in Path("/proc").glob("[0-9]*/stat"):
    try:
      text = path.read_text()
    except OSError:  # It has exited.
      continue
    name = text[text.index("(") + 1:text.rindex(")")]
    fields = text[text.rindex(")") + 2:].split()
    seconds = tick * sum(map(int, fields[11:15]))
    found[int(path.parent.name)] = int(fields[1]), seconds, name
  return found


def processes():
  """{pid: (parent, seconds of processor time, name)} for the whole machine.

  The seconds include those of exited children, so that a loop over short
  programs shows up as the time of its shell.
  """
  return _mac_processes() if sys.platform == "darwin" else _linux_processes()


def tree(root):
  """The part of processes() that is `root` and everything below it."""
  every = processes()

  def is_below(pid):
    while pid != root and pid > 1:
      pid = every[pid][0] if pid in every else 0
    return pid == root

  return {pid: entry for pid, entry in every.items() if is_below(pid)}


def loads(before, after, seconds, root):
  """{pid: (cores used, name)} between two looks, without root's own tree."""
  parents = {pid: entry[0] for pid, entry in {**before, **after}.items()}
  gained = {pid: spent - (before[pid][1] if pid in before else 0.0)
            for pid, (_, spent, _) in after.items()}
  for pid, (_, spent, _) in before.items():
    if pid not in after:  # Now counted by the nearest ancestor that is left.
      while pid > 1 and pid not in after:
        pid = parents.get(pid, 0)
      if pid in gained:
        gained[pid] -= spent

  def is_ours(pid):
    while pid != root and pid > 1:
      pid = parents.get(pid, 0)
    return pid == root

  return {pid: (gain / seconds, after[pid][2]) for pid, gain in gained.items()
          if gain > 0.0 and not is_ours(pid)}


class Watch:
  """Watches from entering to leaving. `busy` then holds who was in the way."""

  def __init__(self, limit=LIMIT, period=PERIOD):
    self.busy = {}  # {pid: [name, most cores used, seconds seen busy]}
    self._limit = limit
    self._period = period
    self._last = processes()
    self._time = time.monotonic()
    self._stop = threading.Event()
    self._thread = threading.Thread(target=self._run, daemon=True)

  def look(self):
    """Takes in the time since the last look. Returns who was busy in it."""
    now, moment = processes(), time.monotonic()
    seconds = moment - self._time
    for pid, (parent, spent, name) in now.items():
      # The time of a process that has exited reads 0 until its parent asks.
      if pid in self._last and self._last[pid][1] > spent:
        now[pid] = parent, self._last[pid][1], name
    busy = {pid: use for pid, use in
            loads(self._last, now, seconds, os.getpid()).items()
            if use[0] > self._limit}
    for pid, (cores, name) in busy.items():
      entry = self.busy.setdefault(pid, [name, 0.0, 0.0])
      entry[1] = max(entry[1], cores)
      entry[2] += seconds
    self._last, self._time = now, moment
    return busy

  def _run(self):
    while not self._stop.wait(self._period):
      self.look()

  def __enter__(self):
    self._thread.start()
    return self

  def __exit__(self, *_):
    self._stop.set()
    self._thread.join()
    if time.monotonic() - self._time > 0.5:  # Less says nothing.
      self.look()

  def report(self):
    """One line per process, the busiest first."""
    ranked = sorted(self.busy.items(), key=lambda item: -item[1][1])
    lines = [f"{name[-100:]} (pid {pid}): up to {cores:.1f} cores, busy for "
             f"{seconds:.0f} s" for pid, (name, cores, seconds) in ranked]
    more = [f"and {len(lines) - 15} more"] if len(lines) > 15 else []
    return lines[:15] + more
