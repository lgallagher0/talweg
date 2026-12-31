#!/bin/bash
# Builds acados 0.6.2 and its QP solver HPIPM for this processor, for the control
# benchmark only. Nothing in talweg/ may link to them.
#
#   tools/tw bench-deps --acados    build if missing (use this: it shares jobs)
#   tools/acados_deps.sh --prefix   only print the install prefix
#
# Needs about 80 MB of sources, which it deletes again. They use the BLASFEO of
# bench_deps.sh, like FATROP. Of acados's other submodules nothing is fetched, so
# there is no code generator and no other QP solver.
#
# As in deps.sh, the directory is named after the hash of this script.
set -euo pipefail

root="${TALWEG_CACHE:-$HOME/.cache/talweg}/deps"
if command -v shasum >/dev/null; then sha="shasum -a 256"; else sha=sha256sum; fi
blasfeo=$("$(dirname "${BASH_SOURCE[0]}")/bench_deps.sh" --prefix)
key=$(cat "${BASH_SOURCE[0]}" <(basename "$blasfeo") | $sha | cut -c1-12)
prefix="$root/acados-$key"
[[ "${1:-}" == "--prefix" ]] && { echo "$prefix"; exit 0; }
[[ -f "$prefix/.complete" ]] && { echo "$prefix"; exit 0; }
[[ -f "$blasfeo/.complete" ]] || { echo "run tools/tw bench-deps first"; exit 1; }

mkdir -p "$root"
if [[ -z "${TALWEG_DEPS_LOCKED:-}" ]]; then
  if command -v lockf >/dev/null; then lock="lockf -k"; else lock=flock; fi
  TALWEG_DEPS_LOCKED=1 exec $lock "$root/.acados-lock" "${BASH_SOURCE[0]}"
fi

# HPIPM has special code for x86 only. On ARM it relies on BLASFEO's kernels.
case "$(uname -m)" in
  arm64|aarch64) native=-mcpu=native hpipm=GENERIC ;;
  *) native=-march=native hpipm=AVX ;;
esac

log="$root/acados-$key.log"
work=$(mktemp -d "$root/build-XXXXXX")
trap 'rm -rf "$work"' EXIT
rm -rf "$prefix"
exec 3>&1 >"$log" 2>&1
trap 'echo "acados_deps.sh failed; see $log" >&3' ERR

expect() {  # folder commit
  local head; head=$(git -C "$1" rev-parse HEAD)
  [[ "$head" == "$2" ]] || { echo "$1: expected $2, got $head"; return 1; }
}

source="$work/acados"
git clone -q --depth 1 -b v0.6.2 https://github.com/acados/acados "$source"
expect "$source" 87c18f18fbcbf86527eb264de4898fb735f7929b
git -C "$source" submodule update -q --init --depth 1 external/hpipm
expect "$source/external/hpipm" 802bbac257037ca890f42107b24de12ba3b21808

# acados wants a later BLASFEO, in which these four functions take more
# arguments. Only implicit integrators call them, and we give discrete dynamics.
perl -pi -e 's/blasfeo_d(row|col)pei?\(.*?\);/abort();/g' \
  "$source"/acados/sim/sim_{gnsf,irk_integrator,lifted_irk_integrator}.c
ln -s "$blasfeo/include" "$source/external/blasfeo/include"

cmake -S "$source" -B "$work/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.10 -DBUILD_SHARED_LIBS=OFF \
  -DACADOS_WITH_SYSTEM_BLASFEO=ON -DCMAKE_PREFIX_PATH="$blasfeo" \
  -DHPIPM_TARGET=$hpipm -DCMAKE_C_FLAGS="-O3 $native"
# Takes its number of jobs from the pool that tw passes on.
ninja -C "$work/build" install
mkdir "$prefix/include/blasfeo"  # Where its headers look for BLASFEO's.
ln -s "$blasfeo/include" "$prefix/include/blasfeo/include"

date >"$prefix/.complete"
echo "$prefix" >&3
