# How slop's own targets are compiled, and the module and test rules.

# Definitions shared by every target. The precompiled headers need them too.
set(SLOP_DEFINITIONS ${SLOP_PLATFORM_DEFINITIONS})
if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
  # Lets tests forbid allocation: core/allocation_test_util.h.
  list(APPEND SLOP_DEFINITIONS -DEIGEN_RUNTIME_NO_MALLOC)
endif()

# GCC sees uninitialized memory, lost attributes and, with AVX-512, reads beyond
# small matrices in correct Eigen code (the address sanitizer finds none), an
# ambiguous `else` in the macros of GoogleTest, and a mistake where a test
# replaces `operator new`.
set(SLOP_GCC_OPTIONS -fmax-errors=5 -Wno-maybe-uninitialized
    -Wno-ignored-attributes -Wno-dangling-else -Wno-array-bounds
    -Wno-stringop-overread -Wno-mismatched-new-delete)

add_library(slop_options INTERFACE)
target_compile_options(slop_options INTERFACE ${SLOP_DEFINITIONS}
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wno-sign-compare>
  $<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>:-ferror-limit=5>
  "$<$<COMPILE_LANG_AND_ID:CXX,GNU>:${SLOP_GCC_OPTIONS}>"
  $<$<AND:$<BOOL:${SLOP_WERROR}>,$<COMPILE_LANGUAGE:CXX>>:-Werror>)

slop_pch(slop_pch_library "${CMAKE_CURRENT_LIST_DIR}/pch_library.h")
slop_pch(slop_pch_test "${CMAKE_CURRENT_LIST_DIR}/pch_test.h")

# slop_test(name file libs...)
#
# Adds one gtest executable, registers it with CTest and lists it for tools/tw.
# Files named *_slow_test.cc are labelled `release`, all others `dev`.
function(slop_test name file)
  add_executable(${name} "${file}")
  target_link_libraries(${name} PRIVATE
    ${ARGN} slop_options slop_pch_test GTest::gmock_main)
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
  set_property(GLOBAL APPEND PROPERTY SLOP_TESTS "${name} ${label}")
endfunction()

# slop_module(name [DEPS modules...] [LIBS libraries...])
#
# Under slop/<name>/, at any depth:
#   *_test.cc       one test executable each, named <module>_<path>
#   *_test_util.cc  helpers for this module's tests and those of its dependents
#   other *.cc      the library slop_<name>
function(slop_module name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "DEPS;LIBS")
  set(dir "${CMAKE_CURRENT_SOURCE_DIR}/slop/${name}")
  file(GLOB_RECURSE sources CONFIGURE_DEPENDS "${dir}/*.cc")
  set(tests ${sources})
  list(FILTER tests INCLUDE REGEX "_test\\.cc$")
  set(utils ${sources})
  list(FILTER utils INCLUDE REGEX "_test_util\\.cc$")
  list(FILTER sources EXCLUDE REGEX "_test(_util)?\\.cc$")

  set(deps ${arg_DEPS})
  list(TRANSFORM deps PREPEND slop_)
  set(util_deps ${deps})
  list(TRANSFORM util_deps APPEND _test_util)

  # A part without sources is headers only.
  foreach(part library utils)
    if(part STREQUAL library)
      set(target slop_${name})
      set(files ${sources})
      set(links ${deps} ${arg_LIBS} slop_deps)
    else()
      set(target slop_${name}_test_util)
      set(files ${utils})
      set(links slop_${name} ${util_deps} GTest::gmock)
    endif()
    if(files)
      add_library(${target} STATIC ${files})
      set(scope PUBLIC)
      target_link_libraries(${target} PRIVATE
        $<BUILD_LOCAL_INTERFACE:slop_options>
        $<BUILD_LOCAL_INTERFACE:slop_pch_library>)
    else()
      add_library(${target} INTERFACE)
      set(scope INTERFACE)
    endif()
    target_link_libraries(${target} ${scope} ${links})
    target_include_directories(${target} ${scope}
      $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
  endforeach()
  set_property(GLOBAL APPEND PROPERTY SLOP_MODULES ${name})

  foreach(file ${tests})
    cmake_path(RELATIVE_PATH file BASE_DIRECTORY "${dir}" OUTPUT_VARIABLE path)
    string(REGEX REPLACE "\\.cc$" "" path "${path}")
    string(REPLACE "/" "_" path "${path}")
    slop_test(${name}_${path} "${file}" slop_${name}_test_util)
  endforeach()
endfunction()

function(slop_write_test_list)
  get_property(tests GLOBAL PROPERTY SLOP_TESTS)
  list(JOIN tests "\n" text)
  file(WRITE "${CMAKE_BINARY_DIR}/tests.txt" "${text}\n")
endfunction()

# Stops if a source of bench/ is in no target, as happens without a word if an
# `if` asks for a variable that nobody sets. Those that need another solver, or
# CUTEst, may be missing.
function(slop_check_programs)
  set(built "")
  foreach(folder bench bench/ocp bench/blasfeo)
    get_property(targets DIRECTORY ${folder} PROPERTY BUILDSYSTEM_TARGETS)
    foreach(target ${targets})
      get_target_property(sources ${target} SOURCES)
      list(TRANSFORM sources REPLACE "^${CMAKE_SOURCE_DIR}/${folder}/" "")
      list(TRANSFORM sources PREPEND "${folder}/")
      list(APPEND built ${sources})
    endforeach()
  endforeach()
  file(GLOB_RECURSE files RELATIVE "${CMAKE_SOURCE_DIR}" CONFIGURE_DEPENDS
       "${CMAKE_SOURCE_DIR}/bench/*.cc")
  list(REMOVE_ITEM files ${built})
  list(FILTER files EXCLUDE REGEX
       "/run_(ocp_)?(ipopt|uno|fatrop|acados|aligator)|/blasfeo/|/bundle\\.cc$")
  if(NOT CUTEST_LIBRARY OR NOT CUTEST_INCLUDE_DIR)
    list(FILTER files EXCLUDE REGEX "^bench/nlp/")
  endif()
  if(files)
    message(FATAL_ERROR "No target builds ${files}")
  endif()
endfunction()
