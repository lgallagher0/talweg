# One program per file, which is also a test: it returns 0 if all went well.
# find_package/ is a project of its own.
file(GLOB files CONFIGURE_DEPENDS "*.cc")
foreach(file ${files})
  cmake_path(RELATIVE_PATH file OUTPUT_VARIABLE name)
  string(REGEX REPLACE "\\.cc$" "" name "${name}")
  string(PREPEND name "example_")
  add_executable(${name} "${file}")
  target_link_libraries(${name} PRIVATE slop slop_options)
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS dev TIMEOUT 60)
  set_property(GLOBAL APPEND PROPERTY SLOP_TESTS "${name} dev")
endforeach()
# The README's program is kept short, so it does not check the result itself.
set_tests_properties(example_pendulum PROPERTIES
                     PASS_REGULAR_EXPRESSION "converged after")

# The README shows the core of pendulum.cc as it is in the file.
add_custom_target(example_readme)  # For `tools/tw test`, which builds first.
add_test(NAME example_readme
         COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_SOURCE_DIR}/check_readme.cmake")
set_tests_properties(example_readme PROPERTIES LABELS dev TIMEOUT 60)
set_property(GLOBAL APPEND PROPERTY SLOP_TESTS "example_readme dev")

# A program of several files that also needs Pinocchio.
add_subdirectory(g1_hurdle)
