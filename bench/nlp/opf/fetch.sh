#!/bin/bash
# Fetches the optimal power flow cases of PGLib-OPF, for benchmarks only, into
# ~/.cache/talweg/pglib-opf (or $TALWEG_PGLIB). About 90 MB.
#
#   bench/nlp/opf/fetch.sh
#
# The cases are data in Matpower's format. Nothing in the repository is run. They
# are licensed under CC BY 4.0; THIRD_PARTY_NOTICES.md has the attribution.
# Exactly one version is accepted: git checks every file against the commit's hash.
set -euo pipefail

url=https://github.com/power-grid-lib/pglib-opf
tag=v23.07
commit=dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3

target="${TALWEG_PGLIB:-$HOME/.cache/talweg/pglib-opf}"
[[ -f "$target/.commit" && "$(cat "$target/.commit")" == "$commit" ]] && {
  echo "$target"; exit 0; }

mkdir -p "$(dirname "$target")"
work=$(mktemp -d "$(dirname "$target")/.pglib-XXXXXX")
trap 'rm -rf "$work"' EXIT
git -c core.symlinks=false clone -q --depth 1 -b "$tag" "$url" "$work/new"
head=$(git -C "$work/new" rev-parse HEAD)
[[ "$head" == "$commit" ]] || {
  echo "pglib-opf $tag: expected $commit, got $head" >&2; exit 1; }
git -C "$work/new" fsck --no-progress
[[ -z "$(git -C "$work/new" status --porcelain)" ]]
rm -rf "$work/new/.git"
echo "$commit" >"$work/new/.commit"
rm -rf "$target"
mv "$work/new" "$target"
echo "$target"
