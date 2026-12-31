# BLASFEO and FATROP for this processor, from `tools/tw bench-deps`, as a
# yardstick for talweg/riccati. `tw bench blasfeo` builds the target
# bench_blasfeo and runs bench/blasfeo.py.
if(NOT BENCH_DEPS)
  return()
endif()

add_executable(kernels_talweg kernels.cc)
target_compile_definitions(kernels_talweg PRIVATE TALWEG_KERNELS)
target_link_libraries(kernels_talweg PRIVATE talweg_riccati talweg_options)

add_executable(kernels_blasfeo kernels.cc)
target_include_directories(kernels_blasfeo SYSTEM PRIVATE ${BENCH_DEPS}/include)
target_link_libraries(kernels_blasfeo PRIVATE ${BENCH_DEPS_BLASFEO}
                                              Eigen3::Eigen talweg_options)

add_executable(kernels_generic kernels.cc)
target_include_directories(kernels_generic SYSTEM
                           PRIVATE ${BENCH_DEPS}/generic/include)
target_link_libraries(
  kernels_generic PRIVATE ${BENCH_DEPS}/generic/lib/libblasfeo.a Eigen3::Eigen
                          talweg_options)

set(programs kernels_talweg kernels_blasfeo kernels_generic)
# A constructor in FATROP's aug_system_solver.hpp is not valid C++20, and GCC
# rejects it. bench/blasfeo.py then leaves out the factorization.
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  list(APPEND programs riccati_fatrop)
  add_executable(riccati_fatrop riccati.cc)
  target_include_directories(riccati_fatrop SYSTEM
                             PRIVATE ${BENCH_DEPS}/include)
  target_link_libraries(
    riccati_fatrop PRIVATE talweg_riccati_test_util talweg ${BENCH_DEPS_FATROP}
                           ${BENCH_DEPS_BLASFEO} talweg_options)
endif()

add_custom_target(bench_blasfeo DEPENDS ${programs})
foreach(program ${programs})
  target_include_directories(${program} PRIVATE ${CMAKE_SOURCE_DIR})
endforeach()
