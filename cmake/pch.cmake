# Machine-wide precompiled headers.
#
# CMake's own precompiled headers live in the build directory and record its
# absolute path, so ccache cannot share them between worktrees. These hold only
# third-party headers, so one copy per set of flags serves every worktree, from
# ~/.cache/talweg/pch/<hash>/.

# Creates an interface target `name` that adds the precompiled `header`.
function(talweg_pch name header)
  add_library(${name} INTERFACE)
  if(NOT TALWEG_PCH OR NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    return()
  endif()
  string(TOUPPER "${CMAKE_BUILD_TYPE}" type)
  set(flags "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${type}}")
  separate_arguments(flags UNIX_COMMAND "${flags}")
  if(TALWEG_NATIVE)
    list(APPEND flags ${TALWEG_NATIVE_FLAG})
  endif()
  list(APPEND flags -std=c++20 -fPIC ${TALWEG_DEFINITIONS})
  if(CMAKE_OSX_SYSROOT)
    list(APPEND flags -isysroot "${CMAKE_OSX_SYSROOT}")
  endif()
  # Real paths name the installed versions, so an upgrade changes the hash.
  set(versions "")
  foreach(package eigen abseil googletest)
    file(REAL_PATH "${TALWEG_PACKAGE_ROOT}/opt/${package}" path)
    list(APPEND versions "${path}")
  endforeach()
  file(READ "${header}" text)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${header}")
  string(SHA256 key
    "${flags};${versions};${CMAKE_CXX_COMPILER};${CMAKE_CXX_COMPILER_VERSION};${text}")
  string(SUBSTRING "${key}" 0 12 key)
  set(dir "$ENV{HOME}/.cache/talweg/pch/${key}")
  set(pch "${dir}/pch.h.pch")

  file(MAKE_DIRECTORY "${dir}")
  file(LOCK "${dir}/lock" GUARD FUNCTION)
  if(NOT EXISTS "${pch}.sum")
    message(STATUS "Precompiling ${name} into ${dir}")
    file(WRITE "${dir}/pch.h" "${text}")
    execute_process(
      COMMAND "${CMAKE_CXX_COMPILER}" ${flags}
        -isystem ${TALWEG_PACKAGE_ROOT}/include/eigen3
        -isystem ${TALWEG_PACKAGE_ROOT}/include
        -x c++-header "${dir}/pch.h" -o "${pch}"
      COMMAND_ERROR_IS_FATAL ANY)
    # Read by ccache in place of hashing the large file at every compile.
    file(WRITE "${pch}.sum" "${key}")
  endif()
  target_compile_options(${name} INTERFACE
    "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include-pch ${pch}>")
endfunction()
