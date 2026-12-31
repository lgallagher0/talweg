# ccache, set up so that worktrees at different paths share results: paths under
# the source tree are made relative to the build directory, which sits at the
# same depth in every worktree.
find_program(TALWEG_CCACHE ccache)
if(TALWEG_CCACHE)
  set(launcher "${TALWEG_CCACHE}"
    "base_dir=${CMAKE_SOURCE_DIR}"
    "cache_dir=$ENV{HOME}/.cache/talweg/ccache"
    "hash_dir=false"
    "pch_external_checksum=true"
    "sloppiness=pch_defines,time_macros"
    "compiler_check=content")
  execute_process(
    COMMAND "${TALWEG_CCACHE}" -d "$ENV{HOME}/.cache/talweg/ccache" -M 8G
    OUTPUT_QUIET)
  set(CMAKE_C_COMPILER_LAUNCHER ${launcher})
  set(CMAKE_CXX_COMPILER_LAUNCHER ${launcher})
endif()
