#pragma once

#include <limits>

#include "Eigen/Core"

// Set by the installed package on x86-64.
#ifdef SLOP_EIGEN_ALIGNMENT
static_assert(EIGEN_MAX_ALIGN_BYTES == SLOP_EIGEN_ALIGNMENT,
              "Eigen aligns memory differently here than in the installed "
              "slop, so they cannot free each other's matrices. Compile for "
              "the same instruction set, such as -march=native, or build slop "
              "with SLOP_NATIVE=OFF.");
#endif

namespace slop {

using Index = Eigen::Index;
using VectorRef = Eigen::Ref<Eigen::VectorXd>;
using ConstVectorRef = Eigen::Ref<const Eigen::VectorXd>;

inline constexpr double kInfinity = std::numeric_limits<double>::infinity();

}  // namespace slop
