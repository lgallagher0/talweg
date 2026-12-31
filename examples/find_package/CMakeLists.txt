# A project outside of talweg that uses the installed package. Its program is the
# one of the README.
#
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=<where talweg is installed>
#   cmake --build build && build/pendulum
cmake_minimum_required(VERSION 3.28)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "")
endif()
project(pendulum LANGUAGES CXX)

find_package(talweg 0.1 REQUIRED)
add_executable(pendulum ../pendulum.cc)
target_link_libraries(pendulum PRIVATE talweg::talweg)
