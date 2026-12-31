# Fails unless README.md contains the core of pendulum.cc word for word: from its first
# comment to the call of Solve, without the indentation of main().
cmake_minimum_required(VERSION 3.28)
file(READ "${CMAKE_CURRENT_LIST_DIR}/../README.md" readme)
file(READ "${CMAKE_CURRENT_LIST_DIR}/pendulum.cc" text)
string(FIND "${text}" "  // A pendulum." first)
string(FIND "${text}" "  std::printf" last)
math(EXPR length "${last} - ${first}")
string(SUBSTRING "${text}" ${first} ${length} text)
string(REPLACE "\n  " "\n" text "\n${text}")
string(FIND "${readme}" "```cpp${text}```\n" at)
if(at EQUAL -1)
  message(FATAL_ERROR "README.md does not show the core of examples/pendulum.cc as it is")
endif()
