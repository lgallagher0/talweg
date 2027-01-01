#!/bin/bash
# Builds the pinned source dependencies once, for every copy of the source tree.
#
#   tools/deps.sh            build if missing, then print the install prefix.
#                            CMake runs this
#   tools/deps.sh --prefix   only print the install prefix
#
# The install directory is named after the hash of this script, so any edit here
# (a new version, a new flag) makes a new copy and leaves the old one alone.
#
# SLOP_NATIVE=OFF builds for any processor of this kind, not just this one.
# CC and CXX pick the compilers, as usual.
set -euo pipefail

# ---------------------------------------------------------------- Platform
# The counterpart of cmake/platform.cmake.
use_native="${SLOP_NATIVE:-ON}"
variant=""  # What the hash of this script does not tell.
[[ "$use_native" == OFF ]] && variant="-portable"
case "$(uname -m)" in
  x86_64) native="-march=native" ;;
  *) native="-mcpu=native" ;;
esac
[[ "$use_native" == OFF ]] && native=""
if [[ "$(uname -s)" == Darwin ]]; then
  sha256() { shasum -a 256 "$@"; }
  with_lock() { exec /usr/bin/lockf -k "$@"; }
  packages=/opt/homebrew
  metis_flags="-I$packages/opt/metis/include"
  metis_libs="-L$packages/opt/metis/lib -lmetis"
  blas_libs="-framework Accelerate"
  fortran="$packages/bin/gfortran"
  shared=.dylib
  jobs=6  # Leaves some for other work.
  export MACOSX_DEPLOYMENT_TARGET=$(sw_vers -productVersion | cut -d. -f1).0
else
  sha256() { sha256sum "$@"; }
  with_lock() { exec flock "$@"; }
  packages=/usr
  metis_flags=""
  metis_libs="-lmetis"
  blas_libs="-llapack -lblas"
  fortran=gfortran
  shared=.so
  jobs=$(nproc)
  # The home folder may be shared by machines of different kinds.
  variant="-$(uname -m)$variant"
fi
native="-O3 $native"

root="${SLOP_CACHE:-$HOME/.cache/slop}/deps"
key=$(sha256 "${BASH_SOURCE[0]}" | cut -c1-12)$variant
prefix="$root/$key"
[[ "${1:-}" == "--prefix" ]] && { echo "$prefix"; exit 0; }
[[ -f "$prefix/.complete" ]] && { echo "$prefix"; exit 0; }

mkdir -p "$root"
if [[ -z "${SLOP_DEPS_LOCKED:-}" ]]; then
  # Two builds may ask at once: the second waits, then finds it complete.
  export SLOP_DEPS_LOCKED=1
  with_lock "$root/.lock" "${BASH_SOURCE[0]}"
fi

log="$root/$key.log"
work=$(mktemp -d "$root/build-XXXXXX")
trap 'rm -rf "$work"' EXIT
rm -rf "$prefix"
exec 3>&1 >"$log" 2>&1
unset MAKEFLAGS  # Job slots of a caller that knows nothing of these builds.
trap 'echo "deps.sh failed; see $log" >&3' ERR


fetch() {  # name url tag commit
  git clone -q --depth 1 -b "$3" "$2" "$work/$1"
  local head; head=$(git -C "$work/$1" rev-parse HEAD)
  [[ "$head" == "$4" ]] || { echo "$1: expected $4, got $head"; return 1; }
}

build() {  # name cmake-args...
  local name=$1; shift
  cmake -S "$work/$name" -B "$work/$name/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DCMAKE_PREFIX_PATH="$packages" -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.10 \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_C_FLAGS="$native" -DCMAKE_CXX_FLAGS="$native" "$@"
  ninja -C "$work/$name/build" -j $jobs install
}

# QDLDL. 32-bit indices, to match Eigen's default sparse storage index.
fetch qdldl https://github.com/osqp/qdldl v0.1.9 \
  af62a6f2c62725b9bc09811177006de037a1e800
build qdldl -DQDLDL_LONG=OFF -DQDLDL_BUILD_SHARED_LIB=OFF \
  -DQDLDL_BUILD_DEMO_EXE=OFF -DQDLDL_UNITTESTS=OFF

# DAQP. The multistage solver needs BLASFEO, which we do not install.
fetch daqp https://github.com/darnstrom/daqp v0.12.1 \
  08b456a40387969999c977dc51a6b4cbf4569deb
build daqp -DDAQP_MULTISTAGE=OFF

# PIQP. Its stagewise backend also needs BLASFEO.
# Its sparse LDL' asks for products that are rounded before they are subtracted.
# A pivot that cancels is then often exactly 0, which turns on refinement. GCC's
# default fuses the two statements anyway, and the pivot is noise. This is
# Clang's default, which does not.
fetch piqp https://github.com/PREDICT-EPFL/piqp v0.8.2 \
  27bfe3a9aa98c6a281ccd43f8745cc7c7bdfb442
build piqp -DBUILD_WITH_BLASFEO=OFF -DBUILD_C_INTERFACE=OFF \
  -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF \
  -DCMAKE_CXX_FLAGS="$native -ffp-contract=on"

# MUMPS: sequential, double precision (which calls single), METIS orderings.
# The copy inside Homebrew's ipopt has no headers and is not linked to a BLAS.
version=5.9.2
curl -fsSL -o "$work/mumps.tar.gz" \
  "https://coin-or-tools.github.io/ThirdParty-Mumps/MUMPS_$version.tar.gz"
echo "652d28a91c7ff886b4a5ea122df4e5d014bdb2eba0545e581be4d8fa50c0ff19  $work/mumps.tar.gz" |
  sha256 -c -
tar xf "$work/mumps.tar.gz" -C "$work"
mumps="$work/MUMPS_$version"
cat >"$mumps/Makefile.inc" <<EOF
LPORDDIR = \$(topdir)/PORD/lib/
IPORD    = -I\$(topdir)/PORD/include/
LPORD    = -L\$(LPORDDIR) -lpord
IMETIS   = $metis_flags
LMETIS   = $metis_libs
ORDERINGSF  = -Dpord -Dmetis
ORDERINGSC  = \$(ORDERINGSF)
LORDERINGS  = \$(LMETIS) \$(LPORD)
IORDERINGSF =
IORDERINGSC = \$(IMETIS) \$(IPORD)
PLAT    =
LIBEXT_SHARED = $shared
LIBEXT  = .a
OUTC    = -o 
OUTF    = -o 
RM      = /bin/rm -f
CC      = cc
FC      = $fortran
FL      = $fortran
AR      = ar vr 
RANLIB  = ranlib
INCSEQ  = -I\$(topdir)/libseq
LIBSEQ  = -L\$(topdir)/libseq -lmpiseq
LIBBLAS = $blas_libs
LIBOTHERS =
CDEFS   = -DAdd_
OPTF    = $native -fPIC -fallow-argument-mismatch
OPTC    = $native -fPIC -I.
OPTL    = -O3
INCS    = \$(INCSEQ)
LIBS    = \$(LIBSEQ)
LIBSEQNEEDED = libseqneeded
EOF
make -C "$mumps" -j $jobs d
mkdir -p "$prefix/include/mumps" "$prefix/lib"
cp "$mumps"/include/*.h "$mumps/libseq/mpi.h" "$prefix/include/mumps/"
cp "$mumps"/lib/lib{dmumps,smumps,mumps_common}.a "$mumps/libseq/libmpiseq.a" \
  "$mumps/PORD/lib/libpord.a" "$prefix/lib/"

# Abseil and GoogleTest again, for the asan preset. Abseil's hash tables change
# layout under the address sanitizer, so the system's copy cannot be used.
fetch absl https://github.com/abseil/abseil-cpp 20260817.0 \
  2065f4ded0558c6f89fee67c8e5228feb4eb960e
fetch googletest https://github.com/google/googletest v1.18.0 \
  063de7e9578f82b369302001269680b4b1553359
if [[ "$(uname -s)" != Darwin ]]; then
  # Distributions ship an Abseil that is too old, and no HiGHS.
  build absl -DCMAKE_CXX_STANDARD=20 -DABSL_PROPAGATE_CXX_STD=ON \
    -DABSL_ENABLE_INSTALL=ON
  rm -rf "$work/absl/build"
  fetch highs https://github.com/ERGO-Code/HiGHS v1.16.1 \
    ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da
  build highs -DBUILD_CXX_EXE=OFF -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF \
    -DZLIB=OFF
fi
asan="-O1 -g1 -fsanitize=address,undefined -fno-omit-frame-pointer"
if "${CXX:-c++}" --version | grep -q "Free Software Foundation"; then
  # With these, GCC no longer sees that the address of a function is not null,
  # which Abseil needs at compile time. The address sanitizer finds those too.
  asan+=" -fno-sanitize=null,nonnull-attribute,returns-nonnull-attribute"
fi
for name in absl googletest; do
  build $name -DCMAKE_INSTALL_PREFIX="$prefix/asan" -DCMAKE_CXX_FLAGS="$asan" \
    -DCMAKE_CXX_STANDARD=20 -DABSL_PROPAGATE_CXX_STD=ON -DABSL_ENABLE_INSTALL=ON
done

date >"$prefix/.complete"
echo "$prefix" >&3
