#!/usr/bin/env python3
"""Compares objectives with the ones that PGLib-OPF publishes, digit by digit.

  tw bench nlp --solver ipopt --config strict --problems opf_case118_ieee,...
  python3 bench/nlp/opf/check_baseline.py bench/raw/nlp-ipopt-strict-named.jsonl

Fails unless every objective rounds to the five digits in BASELINE.md. Also shows
whether the independent checker accepts the point, which is a stricter test.
"""

import pathlib
import sys

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[2]),
                str(pathlib.Path(__file__).resolve().parent)]
import cases  # pylint: disable=wrong-import-position
from common import results  # pylint: disable=wrong-import-position


def main():
  baseline = cases.read_baseline()
  wrong = 0
  for record in results.read(sys.argv[1]):
    name = record["problem"]
    published = f"{baseline[name]['objective']:.4e}"
    ours = f"{record['objective']:.4e}" if record["objective"] else "none"
    good = ours == published
    wrong += not good
    print(f"{name:<36} {published}  {record['objective'] or 0:.8e}  "
          f"{record['checked_status']:<9} {'same' if good else 'DIFFERENT'}")
  print(f"{wrong} differ")
  return 1 if wrong else 0


if __name__ == "__main__":
  sys.exit(main())
