#!/bin/bash
# Installs a build of talweg into a temporary folder, moves that, and builds and
# runs examples/find_package against it as a project of its own.
#
#   tools/test_package.sh [build folder, already built]    default: build/release
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
build=$(cd "${1:-$root/build/release}" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cmake --install "$build" --prefix "$work/first" >"$work/install.log"
mv "$work/first" "$work/package"  # It has to be possible to move it.
cp -r "$root/examples" "$work/examples"

# The compiler of the build, since Release may have flags that others lack.
compiler=$(sed -n 's/^CMAKE_CXX_COMPILER:[A-Z]*=//p' "$build/CMakeCache.txt")
cmake -S "$work/examples/find_package" -B "$work/build" -DCMAKE_CXX_COMPILER="$compiler" \
  -DCMAKE_PREFIX_PATH="$work/package" >"$work/configure.log" ||
  { cat "$work/configure.log"; exit 1; }
cmake --build "$work/build"
"$work/build/pendulum" | grep "converged after"

# The package must not lead back to the source tree or the build.
if grep -rn -e "$root" -e "$build" "$work/package/lib"*/cmake; then
  echo "the package names folders of the source tree" >&2
  exit 1
fi
echo "ok: package of $(du -sh "$work/package" | cut -f1) works"
