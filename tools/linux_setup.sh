#!/bin/bash
# Prepares Ubuntu 24.04, on x86-64 or ARM64, to build, test and benchmark:
#
#   tools/linux_setup.sh           packages for building and testing
#   tools/linux_setup.sh --bench   also CUTEst, CasADi and numpy, at fixed versions
#
# CMake then builds the pinned dependencies (tools/deps.sh) by itself. The IPOPT for
# the benchmarks is in CasADi's package, since Ubuntu's 3.11.9 is too old. The
# CUTEst problems come from a machine with SIFDecode: nlp/cutest/build_problems.py.
set -euo pipefail
cd "$(dirname "$0")/.."

sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  cmake ninja-build ccache git pkg-config g++ gfortran \
  clang-18 clang-format-18 libclang-rt-18-dev llvm-18 \
  libeigen3-dev libgtest-dev libgmock-dev libceres-dev libmetis-dev \
  libopenblas-dev liblapacke-dev \
  python3-dev python3-venv
# perf, for `tools/tw profile`. Kernels of containers and WSL have no such package.
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  "linux-tools-$(uname -r)" ||
  echo "No linux-tools for this kernel, so 'tools/tw profile' will not work."
[[ "${1:-}" == --bench ]] || exit 0

cache=$HOME/.cache/slop
if [[ ! -e $cache/cutest/lib/libcutest_double.so ]]; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq meson
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
  git clone -q --depth 1 -b v2.6.0 https://github.com/ralna/CUTEst "$work/cutest"
  [[ $(git -C "$work/cutest" rev-parse HEAD) == \
     1db1e4a15243eea0cd3da3f6dfec4cb35f1a9500 ]]
  (cd "$work/cutest" && meson setup build --prefix="$cache/cutest" \
     --libdir=lib --buildtype=release -Ddefault_library=shared \
     -Dmodules=false -Dtests=false &&
   meson install -C build) > "$work/log" || { tail -50 "$work/log"; exit 1; }
fi

[[ -e $cache/venv ]] || python3 -m venv "$cache/venv"
"$cache/venv/bin/pip" install -q --only-binary=:all: --no-deps \
  --require-hashes -r bench/requirements.txt
