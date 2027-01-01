# `cmake --install <build> --prefix <folder>` makes a package that other projects
# use with find_package(slop) and the target slop::slop. It holds the
# libraries, the headers, and the dependencies that tools/deps.sh built. Those of
# the system's package manager have to be installed wherever it is used.
# tools/test_package.sh tests it. This is the only way to use slop from another
# project: with add_subdirectory or FetchContent, include paths that start at
# CMAKE_SOURCE_DIR point into that project.

include(CMakePackageConfigHelpers)
set(SLOP_PACKAGE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/slop)

get_property(modules GLOBAL PROPERTY SLOP_MODULES)
foreach(module ${modules})
  set_target_properties(slop_${module} PROPERTIES EXPORT_NAME ${module})
  list(APPEND installed slop_${module})
endforeach()
install(TARGETS slop ${installed} slop_deps slop_jet slop_lapack
                slop_mumps slop_daqp
        EXPORT slopTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(EXPORT slopTargets NAMESPACE slop::
        DESTINATION ${SLOP_PACKAGE_DIR})

install(DIRECTORY slop DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.h" PATTERN "*_test_util.h" EXCLUDE)
install(DIRECTORY third_party/ceres_jet/
        DESTINATION ${SLOP_INSTALLED_DEPS}/ceres_jet)
install(DIRECTORY "${SLOP_DEPS}/include" "${SLOP_DEPS}/lib"
        DESTINATION ${SLOP_INSTALLED_DEPS})

# On x86, matrices can only be shared between objects that align memory alike: see
# SLOP_NATIVE_DEPS in platform.cmake. So pass the flag on, and let
# slop/core/types.h check.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  set(native "")
  if(SLOP_NATIVE)
    set(native ${SLOP_NATIVE_FLAG})
    target_compile_options(slop_deps INTERFACE $<INSTALL_INTERFACE:${native}>)
  endif()
  get_target_property(eigen Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/alignment.cc"
       "#include <Eigen/Core>\nint alignment = EIGEN_MAX_ALIGN_BYTES;\n")
  execute_process(
    COMMAND "${CMAKE_CXX_COMPILER}" ${native} -std=c++20 "-I${eigen}" -E -P
            "${CMAKE_CURRENT_BINARY_DIR}/alignment.cc"
    OUTPUT_VARIABLE alignment COMMAND_ERROR_IS_FATAL ANY)
  string(REGEX MATCH "int alignment = ([0-9]+)" alignment "${alignment}")
  target_compile_definitions(slop_deps INTERFACE
    $<INSTALL_INTERFACE:SLOP_EIGEN_ALIGNMENT=${CMAKE_MATCH_1}>)
endif()

install(FILES LICENSE THIRD_PARTY_NOTICES.md
        DESTINATION ${CMAKE_INSTALL_DOCDIR})

configure_package_config_file(cmake/slopConfig.cmake.in slopConfig.cmake
  INSTALL_DESTINATION ${SLOP_PACKAGE_DIR}
  PATH_VARS SLOP_INSTALLED_DEPS)
write_basic_package_version_file(slopConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/slopConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/slopConfigVersion.cmake"
        DESTINATION ${SLOP_PACKAGE_DIR})
