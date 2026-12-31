# The Python package, in the build folder and as the install component `python`.
# Off unless asked for: tools/tw test python -p python. See README.md.

option(TALWEG_PYTHON "Build the Python package" OFF)
if(NOT TALWEG_PYTHON)
  return()
endif()

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind 3.1 CONFIG REQUIRED)

# The package, complete, so that tests run without installing it.
set(package "${CMAKE_CURRENT_BINARY_DIR}/talweg")
file(GLOB sources CONFIGURE_DEPENDS src/*.cc)
file(GLOB modules CONFIGURE_DEPENDS talweg/*.py talweg/py.typed)
nanobind_add_module(talweg_python NB_SUPPRESS_WARNINGS NOMINSIZE ${sources})
set_target_properties(talweg_python PROPERTIES
  OUTPUT_NAME _talweg LIBRARY_OUTPUT_DIRECTORY "${package}")
target_include_directories(talweg_python PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(talweg_python PRIVATE talweg talweg_options)
foreach(module ${modules})
  cmake_path(GET module FILENAME name)
  configure_file("${module}" "${package}/${name}" COPYONLY)
endforeach()

# Type hints, from the module itself. `lambda_` counts as private.
nanobind_add_stub(talweg_python_stubs MODULE talweg._talweg RECURSIVE
  INCLUDE_PRIVATE
  OUTPUT_PATH "${package}" OUTPUT "${package}/_talweg/__init__.pyi"
  "${package}/_talweg/presets.pyi"
  PYTHON_PATH "${CMAKE_CURRENT_BINARY_DIR}" DEPENDS talweg_python)

install(TARGETS talweg_python LIBRARY DESTINATION talweg COMPONENT python)
install(FILES ${modules} DESTINATION talweg COMPONENT python)
install(DIRECTORY "${package}/_talweg" DESTINATION talweg COMPONENT python)

# One test per file, for tools/tw.
file(GLOB tests CONFIGURE_DEPENDS tests/test_*.py)
foreach(file ${tests})
  cmake_path(GET file STEM name)
  string(REPLACE "test_" "python_" name "${name}")
  add_test(NAME ${name} COMMAND "${Python_EXECUTABLE}" "${file}")
  set_tests_properties(${name} PROPERTIES LABELS dev TIMEOUT 60
    ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR};TALWEG_BUILD_DIR=${CMAKE_BINARY_DIR}")
  set_property(GLOBAL APPEND PROPERTY TALWEG_TESTS "${name} dev")
  # What `tools/tw test` builds first.
  add_custom_target(${name} DEPENDS talweg_python talweg_python_stubs)
endforeach()
# It compares both languages.
file(GLOB examples CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/examples/python/*.py")
foreach(file ${examples})
  cmake_path(GET file STEM name)
  add_dependencies(python_examples example_${name})
endforeach()
