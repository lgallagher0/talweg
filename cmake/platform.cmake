# Everything that depends on the operating system or the processor. Other files
# use the variables and targets set here and never ask what the platform is.
# tools/deps.sh has the same choices for the libraries it builds.

# SLOP_NATIVE_FLAG         optimizes for the processor of this machine
# SLOP_PACKAGE_ROOT        where the package manager installs, if not in the
#                            compiler's default folders
# SLOP_PCH_DEFAULT         whether cmake/pch.cmake supports this platform
# SLOP_PLATFORM_DEFINITIONS  for every source file
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  set(SLOP_NATIVE_FLAG -march=native)
else()
  set(SLOP_NATIVE_FLAG -mcpu=native)
endif()

if(APPLE)
  set(SLOP_PACKAGE_ROOT /opt/homebrew)
  set(SLOP_PCH_DEFAULT ON)
  set(SLOP_PLATFORM_DEFINITIONS -DACCELERATE_NEW_LAPACK)
  list(APPEND CMAKE_PREFIX_PATH ${SLOP_PACKAGE_ROOT}
       ${SLOP_PACKAGE_ROOT}/opt/metis)
  # Homebrew keeps one folder per package, which find_library does not search.
  list(APPEND CMAKE_LIBRARY_PATH ${SLOP_PACKAGE_ROOT}/opt/gcc/lib/gcc/current)
else()
  set(SLOP_PACKAGE_ROOT "")
  set(SLOP_PCH_DEFAULT OFF)
  set(SLOP_PLATFORM_DEFINITIONS "")
endif()
option(SLOP_PCH "Use the machine-wide precompiled headers"
       ${SLOP_PCH_DEFAULT})

# SLOP_NATIVE_DEPS  whether tools/deps.sh builds for this processor too
#
# On x86, Eigen aligns memory by the widest vector it may use. Two objects
# compiled for different instruction sets can then not free each other's
# matrices, so the dependencies need the same flags as slop. Elsewhere, one
# copy of the dependencies does for all build types.
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  set(is_release ON)
else()
  set(is_release OFF)
endif()
option(SLOP_NATIVE
  "Use every instruction of this machine. Off for binaries that run elsewhere"
  ${is_release})
if(SLOP_NATIVE)
  add_compile_options(${SLOP_NATIVE_FLAG})
  set(SLOP_NATIVE_DEPS ON)
elseif(SLOP_NATIVE_FLAG STREQUAL "-march=native" OR is_release)
  set(SLOP_NATIVE_DEPS OFF)
else()
  set(SLOP_NATIVE_DEPS ON)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  # See tools/deps.sh.
  string(APPEND CMAKE_CXX_FLAGS_ASAN
         " -fno-sanitize=null,nonnull-attribute,returns-nonnull-attribute")
endif()

if(NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  # The check for uses of a stack frame after its return makes Eigen's products
  # up to 1000 times slower here. Builds on x86-64 have it.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    string(APPEND CMAKE_CXX_FLAGS_ASAN " --param=asan-use-after-return=0")
  else()
    string(APPEND CMAKE_CXX_FLAGS_ASAN
           " -fsanitize-address-use-after-return=never")
  endif()
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Asan" AND NOT APPLE)
  # Eigen would use its own allocator under the address sanitizer, and could not
  # free matrices from dependencies that were built without it.
  add_compile_definitions(EIGEN_MALLOC_ALREADY_ALIGNED=1)
endif()

# Dense BLAS and LAPACK 3.7 or later, with 32-bit integers. Only
# slop/core/lapack.cc calls it.
add_library(slop_lapack INTERFACE)
if(APPLE)
  # With the current, not the 1999, LAPACK interface.
  target_link_libraries(slop_lapack INTERFACE "-framework Accelerate")
else()
  set(SLOP_NEEDS_LAPACK ON)
  set(SLOP_LAPACK "" CACHE STRING
      "The LAPACK to use, as FindLAPACK's BLA_VENDOR names it. Empty: OpenBLAS, or any other")
  set(BLA_SIZEOF_INTEGER 4)
  if(SLOP_LAPACK)
    set(BLA_VENDOR ${SLOP_LAPACK})
    find_package(LAPACK REQUIRED)
  else()
    set(BLA_VENDOR OpenBLAS)
    find_package(LAPACK QUIET)
    if(NOT LAPACK_FOUND)
      set(BLA_VENDOR All)
      find_package(LAPACK REQUIRED)
    endif()
  endif()
  target_link_libraries(slop_lapack INTERFACE LAPACK::LAPACK)

  include(CheckFunctionExists)
  set(CMAKE_REQUIRED_LIBRARIES LAPACK::LAPACK)
  check_function_exists(dsytrf_rk_ SLOP_LAPACK_IS_RECENT)
  check_function_exists(openblas_set_num_threads SLOP_LAPACK_IS_OPENBLAS)
  unset(CMAKE_REQUIRED_LIBRARIES)
  if(NOT SLOP_LAPACK_IS_RECENT)
    message(FATAL_ERROR
      "slop needs LAPACK 3.7 or later, with dsytrf_rk: ${LAPACK_LIBRARIES}")
  endif()
  if(SLOP_LAPACK_IS_OPENBLAS)
    target_compile_definitions(slop_lapack INTERFACE SLOP_OPENBLAS)
  endif()
endif()
