"""Selects the power flow problems. Writes problems.json and networks.json.

  bench/nlp/opf/fetch.sh && python3 bench/nlp/opf/make_opf_list.py

The rule, written down when only IPOPT had run, on the cases that prove the model
right (check_baseline.py) and on the largest, to see what fits in memory:

1. Candidates are the networks of PGLib-OPF with at least MIN_BUSES buses.
   MAX_BUSES is the largest there is: IPOPT solves it on this machine in 8
   minutes and 2 GB.
2. Networks from the same source whose sizes differ by less than 5% from the next
   are one group: often they are the same grid on another day. A group gives at
   most one problem.
3. The range of sizes is split into BINS parts of equal ratio. Each takes its first
   PER_BIN groups in the order of a hash of the name, and of each group the first
   network in the same order. Parts with fewer groups give fewer problems.
4. Counting from the largest part down, and in hash order within each, problems
   take turns: normal, congested (api) and small angle (sad) conditions, and
   tuning and hold-out half. That spreads both over all sizes. networks.json
   lists the half of every network in a chosen group.

No rule looks at whether, or how fast, any solver succeeds.
"""

import collections
import hashlib
import json
import math
import re

import cases

MIN_BUSES, MAX_BUSES = 100, 78484
BINS = 10
PER_BIN = 4
CONDITIONS = ("base", "api", "sad")
HALVES = ("opf-tune", "opf-holdout")


def digest(text):
  return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def group_networks(buses):
  """Lists of networks from one source with similar sizes."""
  sources = collections.defaultdict(list)
  for network in buses:
    source = re.fullmatch(r"case\d+([a-z]*_.*)", network)[1].split("_", 1)[1]
    sources[source].append(network)
  groups = []
  for networks in sources.values():
    networks.sort(key=lambda n: buses[n])
    last = None
    for n in networks:
      if last is not None and buses[n] < 1.05 * buses[last]:
        groups[-1].append(n)
      else:
        groups.append([n])
      last = n
  return groups


def main():
  baseline = cases.read_baseline()
  buses = {}
  for name, case in baseline.items():
    network, condition = cases.split_name(name)
    if condition == "base" and MIN_BUSES <= case["buses"] <= MAX_BUSES:
      buses[network] = case["buses"]
  bins = [[] for _ in range(BINS)]
  for group in group_networks(buses):
    group.sort(key=digest)
    position = math.log(buses[group[0]] / MIN_BUSES) / math.log(
        MAX_BUSES / MIN_BUSES)
    bins[min(BINS - 1, int(BINS * position))].append(group)

  chosen, halves = [], {}
  for members in reversed(bins):
    members.sort(key=lambda group: digest(group[0]))
    for group in members[:PER_BIN]:
      condition = CONDITIONS[len(chosen) % len(CONDITIONS)]
      half = HALVES[len(chosen) % len(HALVES)]
      suffix = "" if condition == "base" else f"__{condition}"
      case = baseline[f"opf_{group[0]}{suffix}"]
      chosen.append(dict(name=f"opf_{group[0]}{suffix}", half=half,
                         condition=condition, **case))
      halves.update({network: half for network in group})
  chosen.sort(key=lambda p: (p["buses"], p["name"]))
  lines = ",\n".join(json.dumps(p) for p in chosen)
  (cases.HERE / "problems.json").write_text(f"[\n{lines}\n]\n")
  (cases.HERE / "networks.json").write_text(
      json.dumps(dict(sorted(halves.items())), indent=0) + "\n")
  for half in HALVES:
    names = [p for p in chosen if p["half"] == half]
    print(f"{half}: {len(names)}")
    for p in names:
      print(f"  {p['name']:<36} {p['buses']:6} buses {p['branches']:7} branches")


if __name__ == "__main__":
  main()
