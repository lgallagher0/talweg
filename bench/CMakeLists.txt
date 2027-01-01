# Benchmark problems, runners and the independent checker. Skips whatever this
# machine lacks. `tw bench nlp` builds the target bench_nlp and runs nlp.py.

# Compiled problems are loaded at run time.
set(BENCH_SUFFIX BENCH_LIBRARY_SUFFIX="${CMAKE_SHARED_LIBRARY_SUFFIX}")

# Plain C++. Must never link slop: the checker judges slop.
add_library(bench_checker STATIC common/kkt_checker.cc common/solution_file.cc)
target_include_directories(bench_checker PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(bench_checker PRIVATE slop_options)
slop_test(bench_kkt_checker_test
            "${CMAKE_CURRENT_SOURCE_DIR}/common/kkt_checker_test.cc"
            bench_checker)

add_library(bench_slop_config STATIC common/slop_config.cc)
target_link_libraries(bench_slop_config PUBLIC slop PRIVATE slop_options)

# FATROP and BLASFEO for this processor, if `tools/tw bench-deps` built them.
execute_process(COMMAND ${CMAKE_SOURCE_DIR}/tools/bench_deps.sh --prefix
                OUTPUT_VARIABLE BENCH_DEPS OUTPUT_STRIP_TRAILING_WHITESPACE)
if(EXISTS "${BENCH_DEPS}/.complete")
  set(BENCH_DEPS_FATROP
      ${BENCH_DEPS}/lib/libfatrop${CMAKE_SHARED_LIBRARY_SUFFIX})
  set(BENCH_DEPS_BLASFEO
      ${BENCH_DEPS}/lib/libblasfeo${CMAKE_SHARED_LIBRARY_SUFFIX})
else()
  message(STATUS "No FATROP for this processor; `tools/tw bench-deps` builds it")
  set(BENCH_DEPS "")
endif()
# IPOPT 3.14, installed or else from CasADi's Python package. Ubuntu 24.04 has
# 3.11.9, which lacks the limit on wall time that the runners set.
file(GLOB CASADI_DIR
     "$ENV{HOME}/.cache/slop/venv/lib/python*/site-packages/casadi")
find_library(IPOPT_LIBRARY ipopt PATHS ${CASADI_DIR})
find_path(IPOPT_INCLUDE_DIR IpIpoptApplication.hpp PATHS ${CASADI_DIR}/include
          PATH_SUFFIXES coin-or coin)
set(IPOPT_LIBRARIES ${IPOPT_LIBRARY})
if(CASADI_DIR AND IPOPT_LIBRARY MATCHES "^${CASADI_DIR}")
  # CasADi's OpenBLAS is built for old processors. The first one loaded is used.
  list(PREPEND IPOPT_LIBRARIES -Wl,--no-as-needed slop_lapack)
endif()

# acados, if `tools/tw bench-deps --acados` built it.
execute_process(COMMAND ${CMAKE_SOURCE_DIR}/tools/acados_deps.sh --prefix
                OUTPUT_VARIABLE ACADOS OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT EXISTS "${ACADOS}/.complete")
  message(STATUS "No acados; `tools/tw bench-deps --acados` builds it")
  set(ACADOS "")
endif()

add_subdirectory(ocp)
add_subdirectory(blasfeo)

add_library(bench_nist STATIC least_squares/nist.cc)
target_link_libraries(bench_nist PUBLIC slop PRIVATE slop_options)
# `tw bench least_squares`
add_executable(bench_least_squares least_squares/bench_least_squares.cc)
target_link_libraries(bench_least_squares
                      PRIVATE bench_nist bench_slop_config slop_options)
slop_test(bench_nist_test
            "${CMAKE_CURRENT_SOURCE_DIR}/least_squares/nist_test.cc"
            bench_nist)
target_compile_definitions(
  bench_nist_test PRIVATE
  NIST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/least_squares/nist.txt")

# `tw run bench_riccati -p release`
add_executable(bench_riccati riccati.cc)
target_link_libraries(bench_riccati PRIVATE slop_riccati_test_util slop
                                            slop_options)

# `tw run bench_linalg -p release`
add_executable(bench_linalg linalg.cc)
target_link_libraries(bench_linalg PRIVATE slop_linalg_test_util slop
                                           slop_options)

# `tw run bench_box_ddp -p release`
add_executable(bench_box_ddp box_ddp.cc)
target_link_libraries(bench_box_ddp PRIVATE slop slop_options)

# `tw bench bundle`
if(TARGET slop_ceres_test_util)
  add_executable(bench_bundle least_squares/bundle.cc)
  target_link_libraries(bench_bundle PRIVATE slop_ceres_test_util slop
                                             slop_options)
endif()

# Power flow problems. Plain C++, like the checker.
add_library(bench_opf STATIC nlp/nlp_problem.cc nlp/opf/matpower_case.cc
                             nlp/opf/opf_problem.cc)
target_include_directories(bench_opf PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(bench_opf PRIVATE slop_options)
slop_test(bench_opf_problem_test
            "${CMAKE_CURRENT_SOURCE_DIR}/nlp/opf/opf_problem_test.cc"
            bench_opf)

# On Linux, tools/linux_setup.sh puts it there.
set(CUTEST_ROOT "$ENV{HOME}/.cache/slop/cutest")
find_library(CUTEST_LIBRARY cutest_double HINTS "${CUTEST_ROOT}/lib")
find_path(CUTEST_INCLUDE_DIR cutest.h HINTS "${CUTEST_ROOT}/include")
if(NOT CUTEST_LIBRARY OR NOT CUTEST_INCLUDE_DIR)
  message(STATUS "CUTEst not found; skipping the NLP benchmark programs")
  return()
endif()

add_library(bench_cutest STATIC nlp/cutest/cutest_problem.cc
                                nlp/open_problem.cc)
target_include_directories(bench_cutest PUBLIC ${CMAKE_SOURCE_DIR}
                           PRIVATE ${CUTEST_INCLUDE_DIR})
target_link_libraries(bench_cutest PUBLIC bench_opf ${CUTEST_LIBRARY}
                      PRIVATE slop_options)
target_compile_definitions(bench_cutest PRIVATE ${BENCH_SUFFIX})

add_custom_target(bench_nlp)

# bench_nlp_program(name source libraries...)
function(bench_nlp_program name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE bench_cutest bench_checker
                                        slop_options ${ARGN})
  add_dependencies(bench_nlp ${name})
endfunction()

bench_nlp_program(check_solution nlp/check_solution.cc)
bench_nlp_program(check_derivatives nlp/check_derivatives.cc)

if(IPOPT_LIBRARY AND IPOPT_INCLUDE_DIR)
  bench_nlp_program(run_ipopt nlp/run_ipopt.cc ${IPOPT_LIBRARIES})
  target_include_directories(run_ipopt SYSTEM PRIVATE ${IPOPT_INCLUDE_DIR})
endif()

# Uno comes with CasADi's Python package.
if(CASADI_DIR AND EXISTS "${CASADI_DIR}/libuno${CMAKE_SHARED_LIBRARY_SUFFIX}")
  bench_nlp_program(run_uno nlp/run_uno.cc
                    ${CASADI_DIR}/libuno${CMAKE_SHARED_LIBRARY_SUFFIX})
  target_include_directories(run_uno SYSTEM PRIVATE ${CASADI_DIR}/include/uno)
  set_target_properties(run_uno PROPERTIES BUILD_RPATH ${CASADI_DIR})
endif()

bench_nlp_program(run_slop nlp/run_slop.cc bench_slop_config)
