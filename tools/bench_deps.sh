#!/bin/bash
# Builds FATROP and BLASFEO for this processor, for the control benchmark only.
# Nothing in talweg/ may link to them.
#
#   tools/tw bench-deps            build if missing (use this: it shares jobs)
#   tools/bench_deps.sh --prefix   only print the install prefix
#
# CasADi's package has the same FATROP, but its BLASFEO is built for no processor
# in particular, so its times say little. Installs:
#
#   lib/libfatrop, lib/libblasfeo   for this processor
#   generic/lib/libblasfeo.a        the same without special kernels, to compare
#
# Kept apart from deps.sh so that a change here does not rebuild everything else.
# As there, the directory is named after the hash of this script.
set -euo pipefail

root="${TALWEG_CACHE:-$HOME/.cache/talweg}/deps"
if command -v shasum >/dev/null; then sha="shasum -a 256"; else sha=sha256sum; fi
key=$($sha "${BASH_SOURCE[0]}" | cut -c1-12)
prefix="$root/bench-$key"
[[ "${1:-}" == "--prefix" ]] && { echo "$prefix"; exit 0; }
[[ -f "$prefix/.complete" ]] && { echo "$prefix"; exit 0; }

mkdir -p "$root"
if [[ -z "${TALWEG_DEPS_LOCKED:-}" ]]; then
  if command -v lockf >/dev/null; then lock="lockf -k"; else lock=flock; fi
  TALWEG_DEPS_LOCKED=1 exec $lock "$root/.bench-lock" "${BASH_SOURCE[0]}"
fi

# BLASFEO's name for this processor. On x86 its build picks one.
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) target=ARMV8A_APPLE_M1 ;;
  *-aarch64) target=ARMV8A_ARM_CORTEX_A76 ;;
  *) target=X64_AUTOMATIC ;;
esac

# GCC on x86 takes -mcpu to mean -mtune.
case "$(uname -m)" in
  arm64|aarch64) native=-mcpu=native ;;
  *) native=-march=native ;;
esac

log="$root/bench-$key.log"
work=$(mktemp -d "$root/build-XXXXXX")
trap 'rm -rf "$work"' EXIT
rm -rf "$prefix"
exec 3>&1 >"$log" 2>&1
trap 'echo "bench_deps.sh failed; see $log" >&3' ERR

fetch() {  # name url tag commit
  git clone -q --depth 1 -b "$3" "$2" "$work/$1"
  local head; head=$(git -C "$work/$1" rev-parse HEAD)
  [[ "$head" == "$4" ]] || { echo "$1: expected $4, got $head"; return 1; }
}

build() {  # source build-name install-prefix cmake-args...
  local source=$1 name=$2 install=$3; shift 3
  cmake -S "$work/$source" -B "$work/$name" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$install" \
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_NAME_DIR="$prefix/lib" \
    -DCMAKE_INSTALL_RPATH="$prefix/lib" -DCMAKE_POLICY_VERSION_MINIMUM=3.10 "$@"
  # Takes its number of jobs from the pool that tw passes on.
  ninja -C "$work/$name" install
}

fetch blasfeo https://github.com/giaf/blasfeo 0.1.4.3 \
  5cb0a065895479e7dc54c1771fec48548aec0746
# BLASFEO sets its own compiler flags for each target.
build blasfeo blasfeo-native "$prefix" -DTARGET=$target \
  -DLA=HIGH_PERFORMANCE -DBUILD_SHARED_LIBS=ON -DBLASFEO_EXAMPLES=OFF
build blasfeo blasfeo-generic "$prefix/generic" -DTARGET=GENERIC \
  -DLA=HIGH_PERFORMANCE -DBUILD_SHARED_LIBS=OFF -DBLASFEO_EXAMPLES=OFF

# CasADi 3.8.2 has the solver of the tag v1.1.8 with fixes to the C interface, so
# this takes the same: with the tag's own interface, callbacks that fill all
# stages at once crash. Its two fixes for that are in the later commit.
# FATROP's own option to build BLASFEO takes whatever is newest, so it stays off.
fetch fatrop https://github.com/meco-group/fatrop v1.1.8 \
  adbaed9b912b87c1d7dff89a70cc39632014a8f8
interface=9fb3502f5e3720dbe1a484b1088370dac778a5c1
git -C "$work/fatrop" fetch -q --depth 1 origin $interface
git -C "$work/fatrop" checkout -q $interface -- c_interface
build fatrop fatrop-native "$prefix" -DWITH_BUILD_BLASFEO=OFF \
  -DCMAKE_PREFIX_PATH="$prefix" -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF \
  -DBUILD_WITH_C_INTERFACE=ON -DCMAKE_CXX_FLAGS="-O3 $native" \
  -DCMAKE_C_FLAGS="-O3 $native"

echo "$target" >"$prefix/target"
date >"$prefix/.complete"
echo "$prefix" >&3
