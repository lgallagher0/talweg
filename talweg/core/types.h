#pragma once

#include <limits>

#include "Eigen/Core"

// Set by the installed package.
#ifdef TALWEG_EIGEN_ALIGNMENT
static_assert(
    EIGEN_MAX_ALIGN_BYTES == TALWEG_EIGEN_ALIGNMENT,
    "Eigen aligns memory differently here than in the installed "
    "talweg, so they cannot free each other's matrices. Compile for "
    "the same instruction set, such as -march=native, or build talweg "
    "with TALWEG_NATIVE=OFF.");
#endif

namespace talweg {

using Index = Eigen::Index;
using VectorRef = Eigen::Ref<Eigen::VectorXd>;
using ConstVectorRef = Eigen::Ref<const Eigen::VectorXd>;

inline constexpr double kInfinity = std::numeric_limits<double>::infinity();

}  // namespace talweg
