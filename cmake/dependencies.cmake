# External libraries. The system's package manager supplies most; tools/deps.sh
# builds the rest into a shared folder named after the hash of that script.

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/deps.sh")
# Quick when they exist; otherwise this builds them, once.
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env TALWEG_NATIVE=${TALWEG_NATIVE_DEPS}
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/deps.sh"
  OUTPUT_VARIABLE TALWEG_DEPS OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)

if(CMAKE_BUILD_TYPE STREQUAL "Asan")
  # See deps.sh. First on the include path, ahead of the system's headers.
  set(absl_DIR "${TALWEG_DEPS}/asan/lib/cmake/absl")
  set(GTest_DIR "${TALWEG_DEPS}/asan/lib/cmake/GTest")
  include_directories(BEFORE SYSTEM "${TALWEG_DEPS}/asan/include")
elseif(EXISTS "${TALWEG_DEPS}/lib/cmake/absl")
  set(absl_DIR "${TALWEG_DEPS}/lib/cmake/absl")
endif()
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(absl REQUIRED)
find_package(GTest REQUIRED)
find_package(Threads REQUIRED)
if(TALWEG_HIGHS)
  if(EXISTS "${TALWEG_DEPS}/lib/cmake/highs")
    set(highs_DIR "${TALWEG_DEPS}/lib/cmake/highs")
  endif()
  find_package(highs QUIET)
  if(NOT highs_FOUND)
    message(STATUS "HiGHS not found: building without SLP and SLQP")
  endif()
endif()
find_package(Ceres QUIET)

# Normal variables, so a new deps.sh hash is never hidden by the CMake cache.
set(piqp_DIR "${TALWEG_DEPS}/lib/cmake/piqp")
set(qdldl_DIR "${TALWEG_DEPS}/lib/cmake/qdldl")
find_package(piqp REQUIRED)
find_package(qdldl REQUIRED)

# Where install.cmake puts a copy of TALWEG_DEPS, inside the package.
set(TALWEG_INSTALLED_DEPS lib/talweg_deps)

# Adds include folders and archives of TALWEG_DEPS to an interface target.
function(talweg_use_deps target)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "INCLUDES;ARCHIVES")
  set(installed "$<INSTALL_PREFIX>/${TALWEG_INSTALLED_DEPS}")
  foreach(dir ${arg_INCLUDES})
    target_include_directories(${target} SYSTEM INTERFACE
      "$<BUILD_INTERFACE:${TALWEG_DEPS}/${dir}>"
      "$<INSTALL_INTERFACE:${installed}/${dir}>")
  endforeach()
  foreach(name ${arg_ARCHIVES})
    target_link_libraries(${target} INTERFACE
      "$<BUILD_INTERFACE:${TALWEG_DEPS}/lib/lib${name}.a>"
      "$<INSTALL_INTERFACE:${installed}/lib/lib${name}.a>")
  endforeach()
endfunction()

# #include "daqp/api.h"
add_library(talweg_daqp INTERFACE)
talweg_use_deps(talweg_daqp INCLUDES include ARCHIVES daqpstat)

# #include "mumps/dmumps_c.h". Sequential, with METIS.
find_library(TALWEG_METIS metis REQUIRED)
find_library(TALWEG_GFORTRAN NAMES gfortran libgfortran.so.5 REQUIRED)
add_library(talweg_mumps INTERFACE)
talweg_use_deps(talweg_mumps INCLUDES include include/mumps
  ARCHIVES dmumps smumps mumps_common pord mpiseq)
target_link_libraries(talweg_mumps INTERFACE
  "${TALWEG_METIS}" "${TALWEG_GFORTRAN}" talweg_lapack)

# #include "ceres/jet.h", without needing Ceres.
add_library(talweg_jet INTERFACE)
target_include_directories(talweg_jet SYSTEM INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/ceres_jet>
  $<INSTALL_INTERFACE:$<INSTALL_PREFIX>/${TALWEG_INSTALLED_DEPS}/ceres_jet>)

# Everything a module may use. Static archives cost nothing when unused.
add_library(talweg_deps INTERFACE)
target_compile_features(talweg_deps INTERFACE cxx_std_20)
target_link_libraries(talweg_deps INTERFACE
  talweg_jet talweg_lapack talweg_mumps talweg_daqp
  Eigen3::Eigen piqp::piqp qdldl::qdldlstatic Threads::Threads
  absl::check absl::flat_hash_map absl::flat_hash_set absl::function_ref
  absl::inlined_vector absl::log absl::span absl::status absl::statusor
  absl::str_format absl::strings absl::synchronization absl::time)
if(highs_FOUND)
  target_link_libraries(talweg_deps INTERFACE highs::highs)
  target_compile_definitions(talweg_deps INTERFACE TALWEG_HIGHS)
endif()
