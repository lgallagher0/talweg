#!/usr/bin/env python3
"""Compares talweg's dense kernels and Riccati recursion with BLASFEO, FATROP.

  tw bench-deps          once: builds BLASFEO and FATROP for this processor
  tw bench blasfeo       indicative times
  tw time blasfeo        with the machine to itself

`generic` is BLASFEO without the kernels written for this processor, as in
CasADi's package. See bench/blasfeo/ for what each row does.
"""

import os
import pathlib
import subprocess
import sys

BENCH = pathlib.Path(__file__).resolve().parent
BUILD = pathlib.Path(
    os.environ.get("TALWEG_BUILD_DIR", BENCH.parent / "build/release"))
SIZES = (4, 8, 12, 24, 36, 60)
# Floating-point operations over n^3, to leading order.
WORK = {"dgemm": 2, "dsyrk": 1, "dtrsm": 1, "dpotrf": 1 / 3, "panel": 4 / 3}


def measure(program):
  path = BUILD / "bench/blasfeo" / program
  if not path.exists():
    sys.exit(f"{path} does not exist; run `tools/tw bench-deps` first")
  done = subprocess.run([path], capture_output=True, text=True)
  if done.returncode != 0:
    sys.exit(f"{program} failed: {done.stderr}")
  rows = (line.split() for line in done.stdout.splitlines())
  return {(name, int(n)): float(time) for name, n, time in rows}


def main():
  libraries = [measure(f"kernels_{name}")
               for name in ("talweg", "blasfeo", "generic")]
  print("Kernels in Gflop/s. Ratio: time of talweg over time of BLASFEO.")
  print(f"{'':8}{'n':>4}{'talweg':>9}{'blasfeo':>9}{'generic':>9}{'ratio':>8}")
  for kernel, work in WORK.items():
    for n in SIZES:
      times = [times[kernel, n] for times in libraries]
      speeds = "".join(f"{work * n**3 / t:9.1f}" for t in times)
      print(f"{kernel:8}{n:4}{speeds}{times[0] / times[1]:8.2f}")
  if not (BUILD / "bench/blasfeo/riccati_fatrop").exists():
    print("\nNo comparison with FATROP's factorization: GCC cannot compile it.")
    return
  times = measure("riccati_fatrop")
  print("\nRiccati, 50 stages, n states, n / 2 controls, microseconds. Ratio: "
        "time of talweg\nover time of FATROP, for factorization and solve.")
  print(f"{'':4}{'talweg':>27}{'FATROP':>20}")
  print(f"{'n':>4}{'factor':>9}{'solve':>9}{'both':>9}{'solve':>10}{'both':>10}"
        f"{'ratio':>8}")
  for n in SIZES:
    get = lambda name: times[name, n] / 1e3  # pylint: disable=cell-var-from-loop
    print(f"{n:4}{get('talweg_factor'):9.1f}{get('talweg_solve'):9.1f}"
          f"{get('talweg_both'):9.1f}{get('fatrop_solve'):10.1f}"
          f"{get('fatrop_both'):10.1f}"
          f"{get('talweg_both') / get('fatrop_both'):8.2f}")


if __name__ == "__main__":
  main()
