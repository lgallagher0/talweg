# Control problems. `tw bench ocp` builds the target bench_ocp and runs
# bench/ocp.py, which exports the problems first.

# The exported problems. Must never link talweg: the checker uses this.
add_library(bench_compiled_ocp STATIC compiled_ocp.cc flat_ocp.cc
                                      sequence.cc)
target_include_directories(bench_compiled_ocp PUBLIC ${CMAKE_SOURCE_DIR})
target_compile_definitions(bench_compiled_ocp PRIVATE ${BENCH_SUFFIX})
target_link_libraries(bench_compiled_ocp PUBLIC ${CMAKE_DL_LIBS}
                                         PRIVATE talweg_options bench_checker)

add_custom_target(bench_ocp)
add_custom_target(bench_ocp_times DEPENDS bench_ocp)
add_custom_target(bench_mpc DEPENDS bench_ocp)
add_custom_target(bench_hard DEPENDS bench_ocp)

# bench_ocp_program(name libraries...) builds <name>.cc, or PROGRAM_SOURCE.
function(bench_ocp_program name)
  if(NOT PROGRAM_SOURCE)
    set(PROGRAM_SOURCE ${name}.cc)
  endif()
  add_executable(${name} ${PROGRAM_SOURCE})
  target_link_libraries(${name} PRIVATE bench_compiled_ocp bench_checker
                                        talweg_options ${ARGN})
  # Beside the other solver programs.
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                           ${CMAKE_BINARY_DIR}/bench)
  add_dependencies(bench_ocp ${name})
endfunction()

bench_ocp_program(check_ocp_solution)

find_library(IPOPT_LIBRARY ipopt)
find_path(IPOPT_INCLUDE_DIR IpIpoptApplication.hpp
          PATH_SUFFIXES coin-or coin)
if(IPOPT_LIBRARY AND IPOPT_INCLUDE_DIR)
  bench_ocp_program(run_ocp_ipopt ${IPOPT_LIBRARY})
  target_include_directories(run_ocp_ipopt SYSTEM PRIVATE ${IPOPT_INCLUDE_DIR})
endif()

# FATROP comes with CasADi's Python package.
file(GLOB CASADI_DIR
     "$ENV{HOME}/.cache/talweg/venv/lib/python*/site-packages/casadi")
if(CASADI_DIR AND EXISTS "${CASADI_DIR}/libfatrop${CMAKE_SHARED_LIBRARY_SUFFIX}")
  bench_ocp_program(run_ocp_fatrop
                    ${CASADI_DIR}/libfatrop${CMAKE_SHARED_LIBRARY_SUFFIX}
                    ${CASADI_DIR}/libblasfeo${CMAKE_SHARED_LIBRARY_SUFFIX})
  target_include_directories(run_ocp_fatrop SYSTEM PRIVATE
                             ${CASADI_DIR}/include)
  set_target_properties(run_ocp_fatrop PROPERTIES BUILD_RPATH ${CASADI_DIR})
endif()

# The same program with FATROP and BLASFEO built for this processor.
if(BENCH_DEPS)
  set(PROGRAM_SOURCE run_ocp_fatrop.cc)
  bench_ocp_program(run_ocp_fatrop_native ${BENCH_DEPS_FATROP}
                    ${BENCH_DEPS_BLASFEO})
  unset(PROGRAM_SOURCE)
  target_include_directories(run_ocp_fatrop_native SYSTEM
                             PRIVATE ${BENCH_DEPS}/include)
endif()

if(BENCH_DEPS AND ACADOS)
  bench_ocp_program(run_ocp_acados ${ACADOS}/lib/libacados.a
                    ${ACADOS}/lib/libhpipm.a ${BENCH_DEPS_BLASFEO})
  target_include_directories(run_ocp_acados SYSTEM
                             PRIVATE ${ACADOS}/include
                                     ${ACADOS}/include/hpipm/include
                                     ${BENCH_DEPS}/include)
endif()

# Aligator, where it is installed: configure with
# -DCMAKE_PREFIX_PATH=<its installation>. For comparison only; the library never
# uses it.
find_package(aligator CONFIG QUIET)
if(aligator_FOUND)
  bench_ocp_program(run_ocp_aligator aligator::aligator)
endif()

# The problems as talweg's OcpProblem.
add_library(bench_compiled_stage STATIC compiled_stage.cc)
target_link_libraries(bench_compiled_stage
                      PUBLIC bench_compiled_ocp talweg_problem
                      PRIVATE talweg_options)
talweg_test(bench_compiled_stage_test
            "${CMAKE_CURRENT_SOURCE_DIR}/compiled_stage_test.cc"
            bench_compiled_stage)
if(TALWEG_SOLVER)
  bench_ocp_program(run_ocp_talweg bench_compiled_stage bench_talweg_config)
  bench_ocp_program(run_mpc_talweg bench_compiled_stage bench_talweg_config)
  add_library(bench_loop STATIC closed_loop.cc)
  target_link_libraries(bench_loop PUBLIC bench_compiled_stage talweg
                                   PRIVATE talweg_options)
  talweg_test(bench_closed_loop_test
              "${CMAKE_CURRENT_SOURCE_DIR}/closed_loop_test.cc" bench_loop)
  # `tw run bench_closed_loop -p release`
  bench_ocp_program(bench_closed_loop bench_loop bench_talweg_config)
  # `tw run bench_evaluation -p release`
  bench_ocp_program(bench_evaluation bench_compiled_stage talweg)
  bench_ocp_program(compare_ocp_riccati bench_compiled_stage bench_talweg_config)
  talweg_test(bench_check_ocp_test
              "${CMAKE_CURRENT_SOURCE_DIR}/check_ocp_test.cc"
              bench_compiled_stage bench_checker talweg)
endif()

# All runners that this machine has.
set(RUNNERS "")
foreach(solver talweg ipopt fatrop fatrop_native acados aligator)
  if(TARGET run_ocp_${solver})
    list(APPEND RUNNERS "$<TARGET_FILE:run_ocp_${solver}>")
  endif()
endforeach()
if(RUNNERS)
  list(JOIN RUNNERS "," RUNNERS)
  talweg_test(bench_starts_test "${CMAKE_CURRENT_SOURCE_DIR}/starts_test.cc"
              bench_compiled_ocp)
  target_compile_definitions(bench_starts_test PRIVATE RUNNERS="${RUNNERS}")
  add_dependencies(bench_starts_test bench_ocp)
endif()
