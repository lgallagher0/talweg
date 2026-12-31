// How many instructions this process has retired, on all its threads. Unlike
// time, that hardly depends on what else the machine does.

#pragma once

#include <cstdint>

#ifdef __APPLE__
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace bench {

// 0 where the system does not say.
inline int64_t Instructions() {
#ifdef __APPLE__
  rusage_info_v4 usage;
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4,
                      reinterpret_cast<rusage_info_t*>(&usage)) != 0) {
    return 0;
  }
  return static_cast<int64_t>(usage.ri_instructions);
#else
  return 0;
#endif
}

// The same for processor cycles.
inline int64_t Cycles() {
#ifdef __APPLE__
  rusage_info_v4 usage;
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4,
                      reinterpret_cast<rusage_info_t*>(&usage)) != 0) {
    return 0;
  }
  return static_cast<int64_t>(usage.ri_cycles);
#else
  return 0;
#endif
}

}  // namespace bench
