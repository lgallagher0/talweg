// The solvers behind backends.h, and what they share. Internal to linalg.

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>

#include "talweg/core/thread_pool.h"
#include "talweg/linalg/kkt.h"

namespace talweg {

std::unique_ptr<KktSolver> MakeDenseLdl();
std::unique_ptr<KktSolver> MakeMumps();
std::unique_ptr<KktSolver> MakeDenseCholesky();
std::unique_ptr<KktSolver> MakeSparseCholesky();
std::unique_ptr<KktSolver> MakeSchur(ThreadPool* pool = nullptr);

// Whether a row has D = 0, so that it cannot be folded into the Hessian.
inline bool HasExactRow(const KktSystem& system) {
  return system.dual_regularization == 0.0 &&
         std::ranges::find(system.kinds, RowKind::kExact) != system.kinds.end();
}

// The largest power of two that is not above `x`, which is positive. Scaling by
// powers of two adds no roundoff.
inline double FloorPowerOfTwo(double x) {
  return std::bit_cast<double>(std::bit_cast<std::uint64_t>(x) &
                               0x7ff0000000000000u);
}

// Finds `scale`, made of powers of two, so that the largest entry in each row
// of the symmetric matrix S K S is close to 1. Rows of zeros keep scale 1.
//
// Scaling this way keeps the inertia, and makes the small pivots of a singular
// matrix stand out from those of a badly scaled one.
//
// `row_max(scale, result)` sets result[i] = max_j |scale[i] K(i, j) scale[j]|.
template <typename RowMax>
void Equilibrate(const RowMax& row_max, VectorRef scale, VectorRef work) {
  constexpr int kMaxPasses = 20;
  constexpr double kCloseEnough = 4.0;
  scale.setOnes();
  for (int pass = 0; pass < kMaxPasses; ++pass) {
    row_max(scale, work);
    bool done = true;
    for (Index i = 0; i < scale.size(); ++i) {
      if (work[i] == 0.0) continue;
      if (work[i] > kCloseEnough || work[i] < 1.0 / kCloseEnough) done = false;
      scale[i] = FloorPowerOfTwo(scale[i] / std::sqrt(work[i]));
    }
    if (done) break;
  }
}

}  // namespace talweg
