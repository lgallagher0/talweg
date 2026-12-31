# How talweg's own targets are compiled, and the module and test rules.

# Definitions shared by every target. The precompiled headers need them too.
set(TALWEG_DEFINITIONS ${TALWEG_PLATFORM_DEFINITIONS})
if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
  # Lets tests forbid allocation: core/allocation_test_util.h.
  list(APPEND TALWEG_DEFINITIONS -DEIGEN_RUNTIME_NO_MALLOC)
endif()

# GCC sees uninitialized memory, lost attributes and, with AVX-512, reads beyond
# small matrices in correct Eigen code (the address sanitizer finds none), an
# ambiguous `else` in the macros of GoogleTest, and a mistake where a test
# replaces `operator new`.
set(TALWEG_GCC_OPTIONS -fmax-errors=5 -Wno-maybe-uninitialized
    -Wno-ignored-attributes -Wno-dangling-else -Wno-array-bounds
    -Wno-stringop-overread -Wno-mismatched-new-delete)

add_library(talweg_options INTERFACE)
target_compile_options(talweg_options INTERFACE ${TALWEG_DEFINITIONS}
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wno-sign-compare>
  $<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>:-ferror-limit=5>
  "$<$<COMPILE_LANG_AND_ID:CXX,GNU>:${TALWEG_GCC_OPTIONS}>"
  $<$<AND:$<BOOL:${TALWEG_WERROR}>,$<COMPILE_LANGUAGE:CXX>>:-Werror>)

talweg_pch(talweg_pch_library "${CMAKE_CURRENT_LIST_DIR}/pch_library.h")
talweg_pch(talweg_pch_test "${CMAKE_CURRENT_LIST_DIR}/pch_test.h")

# talweg_test(name file libs...)
#
# Adds one gtest executable, registers it with CTest and lists it for tools/tw.
# Files named *_slow_test.cc are labelled `release`, all others `dev`.
function(talweg_test name file)
  add_executable(${name} "${file}")
  target_link_libraries(${name} PRIVATE
    ${ARGN} talweg_options talweg_pch_test GTest::gmock_main)
  add_test(NAME ${name} COMMAND ${name})
  if(file MATCHES "_slow_test\\.cc$")
    set(label release)
    set(timeout 900)
  else()
    set(label dev)
    set(timeout 60)
  endif()
  if(CMAKE_BUILD_TYPE MATCHES "^(Asan|Tsan)$")
    math(EXPR timeout "5 * ${timeout}")
  endif()
  set_tests_properties(${name} PROPERTIES LABELS ${label} TIMEOUT ${timeout})
  set_property(GLOBAL APPEND PROPERTY TALWEG_TESTS "${name} ${label}")
endfunction()

# talweg_module(name [DEPS modules...] [LIBS libraries...])
#
# Under talweg/<name>/, at any depth:
#   *_test.cc       one test executable each, named <module>_<path>
#   *_test_util.cc  helpers for this module's tests and those of its dependents
#   other *.cc      the library talweg_<name>
function(talweg_module name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "DEPS;LIBS")
  set(dir "${CMAKE_CURRENT_SOURCE_DIR}/talweg/${name}")
  file(GLOB_RECURSE sources CONFIGURE_DEPENDS "${dir}/*.cc")
  set(tests ${sources})
  list(FILTER tests INCLUDE REGEX "_test\\.cc$")
  set(utils ${sources})
  list(FILTER utils INCLUDE REGEX "_test_util\\.cc$")
  list(FILTER sources EXCLUDE REGEX "_test(_util)?\\.cc$")

  set(deps ${arg_DEPS})
  list(TRANSFORM deps PREPEND talweg_)
  set(util_deps ${deps})
  list(TRANSFORM util_deps APPEND _test_util)

  # A part without sources is headers only.
  foreach(part library utils)
    if(part STREQUAL library)
      set(target talweg_${name})
      set(files ${sources})
      set(links ${deps} ${arg_LIBS} talweg_deps)
    else()
      set(target talweg_${name}_test_util)
      set(files ${utils})
      set(links talweg_${name} ${util_deps} GTest::gmock)
    endif()
    if(files)
      add_library(${target} STATIC ${files})
      set(scope PUBLIC)
      target_link_libraries(${target} PRIVATE
        $<BUILD_LOCAL_INTERFACE:talweg_options>
        $<BUILD_LOCAL_INTERFACE:talweg_pch_library>)
    else()
      add_library(${target} INTERFACE)
      set(scope INTERFACE)
    endif()
    target_link_libraries(${target} ${scope} ${links})
    target_include_directories(${target} ${scope}
      $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
  endforeach()
  set_property(GLOBAL APPEND PROPERTY TALWEG_MODULES ${name})

  foreach(file ${tests})
    cmake_path(RELATIVE_PATH file BASE_DIRECTORY "${dir}" OUTPUT_VARIABLE path)
    string(REGEX REPLACE "\\.cc$" "" path "${path}")
    string(REPLACE "/" "_" path "${path}")
    talweg_test(${name}_${path} "${file}" talweg_${name}_test_util)
  endforeach()
endfunction()

function(talweg_write_test_list)
  get_property(tests GLOBAL PROPERTY TALWEG_TESTS)
  list(JOIN tests "\n" text)
  file(WRITE "${CMAKE_BINARY_DIR}/tests.txt" "${text}\n")
endfunction()
