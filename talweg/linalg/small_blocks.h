// Kernels for the small blocks of schur.cc, all stored column by column.

#pragma once

#include <cmath>
#include <type_traits>

#include "Eigen/Core"
#include "talweg/core/types.h"

namespace talweg::small_blocks {

// Pivots smaller than this, relative to the diagonal they started from, may be
// roundoff. A pivoting solver then takes over.
constexpr double kMinPivot = 1e-13;

// Calls f(n), with the usual sizes of points as compile-time constants.
template <typename F>
auto WithSize(int n, const F& f) {
  if (n == 3) return f(std::integral_constant<int, 3>());
  if (n == 2) return f(std::integral_constant<int, 2>());
  return f(n);
}

// In-place Cholesky of the lower triangle. Returns false if it is not clearly
// positive definite.
inline bool Factorize(double* a, int size) {
  return WithSize(size, [a](auto n) {
    for (int j = 0; j < n; ++j) {
      double pivot = a[j + j * n];
      const double before = pivot;
      for (int k = 0; k < j; ++k) pivot -= a[j + k * n] * a[j + k * n];
      if (!(pivot > kMinPivot * before)) return false;
      const double root = std::sqrt(pivot);
      a[j + j * n] = root;
      for (int i = j + 1; i < n; ++i) {
        double value = a[i + j * n];
        for (int k = 0; k < j; ++k) value -= a[i + k * n] * a[j + k * n];
        a[i + j * n] = value / root;
      }
    }
    return true;
  });
}

// x <- L^-1 x, for each column of x.
inline void SolveLower(const double* l, int size, double* x, int columns = 1) {
  WithSize(size, [=](auto n) {
    for (double* column = x; column != x + static_cast<Index>(columns) * n;
         column += n) {
      for (int i = 0; i < n; ++i) {
        double value = column[i];
        for (int k = 0; k < i; ++k) value -= l[i + k * n] * column[k];
        column[i] = value / l[i + i * n];
      }
    }
  });
}

// x <- L^-T x
inline void SolveUpper(const double* l, int size, double* x) {
  WithSize(size, [=](auto n) {
    for (int i = n - 1; i >= 0; --i) {
      double value = x[i];
      for (int k = i + 1; k < n; ++k) value -= l[k + i * n] * x[k];
      x[i] = value / l[i + i * n];
    }
  });
}

// out(i, j) += sign * a_i' b_j for the columns of a and b, which have `inner`
// entries.
template <int kInner, int kRows, int kCols>
void AddProducts(double sign, const double* a, const double* b, int inner,
                 int rows, int cols, double* out, Index stride) {
  Eigen::Map<Eigen::Matrix<double, kRows, kCols>, 0, Eigen::OuterStride<>>
      target(out, rows, cols, Eigen::OuterStride<>(stride));
  const Eigen::Map<const Eigen::Matrix<double, kInner, kRows>> left(a, inner,
                                                                    rows);
  const Eigen::Map<const Eigen::Matrix<double, kInner, kCols>> right(b, inner,
                                                                     cols);
  if (sign > 0.0) {
    target.noalias() += left.transpose().lazyProduct(right);
  } else {
    target.noalias() -= left.transpose().lazyProduct(right);
  }
}

inline void AddProducts(double sign, const double* a, const double* b,
                        int inner, int rows, int cols, double* out,
                        Index stride) {
  constexpr int kAny = Eigen::Dynamic;
  // The usual sizes of cameras, poses and points.
  if (inner == 3) {
    if (rows == 9 && cols == 9) {
      return AddProducts<3, 9, 9>(sign, a, b, inner, rows, cols, out, stride);
    }
    if (rows == 6 && cols == 6) {
      return AddProducts<3, 6, 6>(sign, a, b, inner, rows, cols, out, stride);
    }
    return AddProducts<3, kAny, kAny>(sign, a, b, inner, rows, cols, out,
                                      stride);
  }
  AddProducts<kAny, kAny, kAny>(sign, a, b, inner, rows, cols, out, stride);
}

}  // namespace talweg::small_blocks
