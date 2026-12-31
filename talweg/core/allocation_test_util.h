#pragma once

// Lets a test forbid allocation in Eigen code. Eigen has this check only where
// EIGEN_RUNTIME_NO_MALLOC is defined, which it is not in release builds: there,
// these do nothing.

#include "Eigen/Core"

namespace talweg {

inline void AllowEigenAllocation([[maybe_unused]] bool allowed) {
#ifdef EIGEN_RUNTIME_NO_MALLOC
  Eigen::internal::set_is_malloc_allowed(allowed);
#endif
}

inline bool EigenAllocationAllowed() {
#ifdef EIGEN_RUNTIME_NO_MALLOC
  return Eigen::internal::is_malloc_allowed();
#else
  return true;
#endif
}

}  // namespace talweg
