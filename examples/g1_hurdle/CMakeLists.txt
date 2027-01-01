# Needs the headers of Pinocchio 4 and Boost, and the G1 of example-robot-data.
# Nothing is built without them. `pip install pin example-robot-data` brings all
# three. Then configure, also if there is a build already:
#
#   PINOCCHIO_PREFIX=.../site-packages/cmeel.prefix \
#     tools/tw hold cmake --preset release
#
# Unlike CMAKE_PREFIX_PATH, that leaves the other libraries of this build alone.
#
# Headers only: Pinocchio's library may have been built with another Eigen, and
# what pip installs lacks the headers that its URDF parser needs.
find_path(PINOCCHIO_INCLUDE
  pinocchio/algorithm/constrained-dynamics-derivatives.hpp
  HINTS ENV PINOCCHIO_PREFIX PATH_SUFFIXES include)
find_path(BOOST_INCLUDE boost/property_tree/xml_parser.hpp
  HINTS ENV PINOCCHIO_PREFIX PATH_SUFFIXES include)
find_file(G1_URDF g1_29dof_rev_1_0.urdf
  HINTS ENV PINOCCHIO_PREFIX PATH_SUFFIXES
  share/example-robot-data/robots/g1_description/urdf)
if(NOT PINOCCHIO_INCLUDE OR NOT BOOST_INCLUDE OR NOT G1_URDF)
  message(STATUS "g1_hurdle: no Pinocchio, Boost or example-robot-data")
  return()
endif()
# Other major versions name these functions differently.
file(STRINGS "${PINOCCHIO_INCLUDE}/pinocchio/config.hpp" version
  REGEX "define PINOCCHIO_MAJOR_VERSION")
if(NOT version MATCHES "VERSION 4$")
  message(STATUS "g1_hurdle: needs Pinocchio 4, found: ${version}")
  return()
endif()

add_library(g1_hurdle_parts STATIC problem.cc robot_point.cc support/urdf.cc
            support/robot.cc support/reference.cc)
target_link_libraries(g1_hurdle_parts PUBLIC slop slop_options)
target_include_directories(g1_hurdle_parts SYSTEM PUBLIC
  "${PINOCCHIO_INCLUDE}" "${BOOST_INCLUDE}")
# Pinocchio marks its constrained dynamics as deprecated: "The API will change".
target_compile_options(g1_hurdle_parts PUBLIC -Wno-deprecated-declarations)
target_compile_definitions(g1_hurdle_parts
  # What Pinocchio's own CMake files set.
  PUBLIC BOOST_MPL_LIMIT_LIST_SIZE=30 BOOST_MPL_LIMIT_VECTOR_SIZE=30
         BOOST_MPL_CFG_NO_PREPROCESSED_HEADERS BOOST_FUSION_INVOKE_MAX_ARITY=12
  PUBLIC G1_MOTION="${CMAKE_CURRENT_SOURCE_DIR}/support/jump.txt"
  PRIVATE G1_URDF="${G1_URDF}"
          G1_CAPSULES="${CMAKE_SOURCE_DIR}/bench/ocp/capsules.json")

# Not a test: a solve takes longer than all of the tests.
add_executable(example_g1_hurdle main.cc)
target_link_libraries(example_g1_hurdle PRIVATE g1_hurdle_parts)
# Beside the other examples.
set_target_properties(example_g1_hurdle PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/examples")
