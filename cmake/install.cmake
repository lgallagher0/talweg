# `cmake --install <build> --prefix <folder>` makes a package that other projects
# use with find_package(talweg) and the target talweg::talweg. It holds the
# libraries, the headers, and the dependencies that tools/deps.sh built. Those of
# the system's package manager have to be installed wherever it is used.
# tools/test_package.sh tests it.

include(CMakePackageConfigHelpers)
set(TALWEG_PACKAGE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/talweg)

get_property(modules GLOBAL PROPERTY TALWEG_MODULES)
foreach(module ${modules})
  set_target_properties(talweg_${module} PROPERTIES EXPORT_NAME ${module})
  list(APPEND installed talweg_${module})
endforeach()
install(TARGETS talweg ${installed} talweg_deps talweg_jet talweg_lapack
                talweg_mumps talweg_daqp
        EXPORT talwegTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(EXPORT talwegTargets NAMESPACE talweg::
        DESTINATION ${TALWEG_PACKAGE_DIR})

install(DIRECTORY talweg DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.h" PATTERN "*_test_util.h" EXCLUDE)
install(DIRECTORY third_party/ceres_jet/
        DESTINATION ${TALWEG_INSTALLED_DEPS}/ceres_jet)
install(DIRECTORY "${TALWEG_DEPS}/include" "${TALWEG_DEPS}/lib"
        DESTINATION ${TALWEG_INSTALLED_DEPS})

# On x86, matrices can only be shared between objects that align memory alike: see
# TALWEG_NATIVE_DEPS in platform.cmake. So pass the flag on, and let
# talweg/core/types.h check.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  set(native "")
  if(TALWEG_NATIVE)
    set(native ${TALWEG_NATIVE_FLAG})
    target_compile_options(talweg_deps INTERFACE $<INSTALL_INTERFACE:${native}>)
  endif()
  get_target_property(eigen Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/alignment.cc"
       "#include <Eigen/Core>\nint alignment = EIGEN_MAX_ALIGN_BYTES;\n")
  execute_process(
    COMMAND "${CMAKE_CXX_COMPILER}" ${native} -std=c++20 "-I${eigen}" -E -P
            "${CMAKE_CURRENT_BINARY_DIR}/alignment.cc"
    OUTPUT_VARIABLE alignment COMMAND_ERROR_IS_FATAL ANY)
  string(REGEX MATCH "int alignment = ([0-9]+)" alignment "${alignment}")
  target_compile_definitions(talweg_deps INTERFACE
    $<INSTALL_INTERFACE:TALWEG_EIGEN_ALIGNMENT=${CMAKE_MATCH_1}>)
endif()

install(FILES LICENSE THIRD_PARTY_NOTICES.md
        DESTINATION ${CMAKE_INSTALL_DOCDIR})

configure_package_config_file(cmake/talwegConfig.cmake.in talwegConfig.cmake
  INSTALL_DESTINATION ${TALWEG_PACKAGE_DIR}
  PATH_VARS TALWEG_INSTALLED_DEPS)
write_basic_package_version_file(talwegConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/talwegConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/talwegConfigVersion.cmake"
        DESTINATION ${TALWEG_PACKAGE_DIR})
