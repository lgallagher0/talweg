cmake_minimum_required(VERSION 3.28)

# Build types. Set before project() so that CMake does not fill in its own.
set(CMAKE_CXX_FLAGS_DEV "-O2" CACHE STRING "")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG" CACHE STRING "")
set(CMAKE_CXX_FLAGS_ASAN
    "-O1 -g1 -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer"
    CACHE STRING "")
# The dependencies are not instrumented, so races inside them go unseen.
set(CMAKE_CXX_FLAGS_TSAN "-O1 -g1 -fsanitize=thread -fno-omit-frame-pointer"
    CACHE STRING "")
foreach(type DEV RELEASE ASAN TSAN)
  set(CMAKE_C_FLAGS_${type} "${CMAKE_CXX_FLAGS_${type}}" CACHE STRING "")
endforeach()
set(CMAKE_EXE_LINKER_FLAGS_ASAN "-fsanitize=address,undefined" CACHE STRING "")
set(CMAKE_EXE_LINKER_FLAGS_TSAN "-fsanitize=thread" CACHE STRING "")
set(CMAKE_SHARED_LINKER_FLAGS_TSAN "-fsanitize=thread" CACHE STRING "")
set(CMAKE_MODULE_LINKER_FLAGS_TSAN "-fsanitize=thread" CACHE STRING "")
set(CMAKE_SHARED_LINKER_FLAGS_ASAN "-fsanitize=address,undefined"
    CACHE STRING "")
set(CMAKE_MODULE_LINKER_FLAGS_ASAN "-fsanitize=address,undefined"
    CACHE STRING "")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "")
endif()

project(slop VERSION 0.1.0 DESCRIPTION "Shared Library for Optimization Problems" LANGUAGES C CXX)

option(SLOP_HIGHS "Use HiGHS, which SLP and SLQP need, if it is found" ON)
option(SLOP_WERROR "Treat warnings as errors" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)
include(cmake/platform.cmake)
include(cmake/dependencies.cmake)
include(cmake/ccache.cmake)
include(cmake/pch.cmake)
include(cmake/targets.cmake)

enable_testing()

# Modules and what each may link to. Sources and tests are found by glob, so
# adding a file never edits this list. solver and algorithms need each other,
# which static libraries allow.
slop_module(core)
slop_module(problem DEPS core)
slop_module(linalg DEPS problem)
slop_module(riccati DEPS linalg)
slop_module(qp DEPS linalg)
slop_module(solver DEPS riccati qp algorithms)
slop_module(algorithms DEPS riccati qp solver)
if(Ceres_FOUND)
  slop_module(ceres DEPS solver LIBS Ceres::ceres)
endif()

# The whole library, for benchmarks, examples and users.
add_library(slop INTERFACE)
target_link_libraries(slop INTERFACE slop_solver slop_algorithms)
add_library(slop::slop ALIAS slop)

include(cmake/install.cmake)

add_subdirectory(examples)
add_subdirectory(bench)
slop_check_programs()
add_subdirectory(python)

slop_write_test_list()
