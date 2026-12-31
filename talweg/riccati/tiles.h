// The loops behind kernels.h, on raw memory. Everything is inlined, so that a
// caller whose sizes are constants gets code for exactly those sizes.

#pragma once

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "talweg/riccati/kernels.h"

namespace talweg::riccati::tiles {

// All products come down to one kernel on a small tile of the result,
//   c += scale * a * b,   a: rows x depth, b: depth x cols,
// that holds the tile in registers. The matrices of a stage fit into the first
// cache levels, so nothing is packed except to transpose.
using Packet = Eigen::internal::packet_traits<double>::type;
constexpr Index kWidth = Eigen::internal::unpacket_traits<Packet>::size;
// The packet for rows that do not fill a whole one. Packet itself if there is
// none narrower.
template <typename P>
using Half = typename Eigen::internal::unpacket_traits<P>::half;

// The largest tiles that leave registers for a column of a and an entry of b.
// Fastest of several shapes at 12 to 60 rows, on EPYC 9R14 and Xeon 8488C.
#if defined(EIGEN_VECTORIZE_AVX512)  // 32 registers of 8.
constexpr int kTilePackets = 4;
constexpr Index kTileCols = 6;
#elif defined(EIGEN_VECTORIZE_AVX)   // 16 registers of 4.
constexpr int kTilePackets = 3;
constexpr Index kTileCols = 4;
#elif defined(EIGEN_VECTORIZE_SSE2)  // 16 registers of 2.
constexpr int kTilePackets = 2;
constexpr Index kTileCols = 4;
#else                                // NEON: 32 registers of 2.
constexpr int kTilePackets = 4;
constexpr Index kTileCols = 4;
#endif
constexpr Index kTileRows = kTilePackets * kWidth;

// b(k, j) is b[k * b_row + j * b_col], so that b can also be a transpose.
struct Factor {
  const double* data;
  Index row;
  Index col;
};

template <int kPackets, int kCols, typename Packet = tiles::Packet>
EIGEN_ALWAYS_INLINE void Tile(double scale, Index depth, const double* a,
                              Index lda, Factor b, double* c, Index ldc) {
  using namespace Eigen::internal;  // NOLINT: packet operations.
  constexpr Index kWidth = unpacket_traits<Packet>::size;
  Packet sum[kCols][kPackets];
  for (int j = 0; j < kCols; ++j) {
    for (int i = 0; i < kPackets; ++i) sum[j][i] = pset1<Packet>(0.0);
  }
  for (Index k = 0; k < depth; ++k) {
    Packet column[kPackets];
    for (int i = 0; i < kPackets; ++i) {
      column[i] = ploadu<Packet>(a + k * lda + i * kWidth);
    }
    for (int j = 0; j < kCols; ++j) {
      const Packet v = pset1<Packet>(b.data[k * b.row + j * b.col]);
      for (int i = 0; i < kPackets; ++i) {
        sum[j][i] = pmadd(column[i], v, sum[j][i]);
      }
    }
  }
  const Packet s = pset1<Packet>(scale);
  for (int j = 0; j < kCols; ++j) {
    for (int i = 0; i < kPackets; ++i) {
      double* target = c + j * ldc + i * kWidth;
      pstoreu(target, pmadd(sum[j][i], s, ploadu<Packet>(target)));
    }
  }
}

// The last rows, fewer than fill a packet twice as wide as P.
template <int kCols, typename P>
EIGEN_ALWAYS_INLINE void LastRows(double scale, Index rows, Index depth,
                                  const double* a, Index lda, Factor b,
                                  double* c, Index ldc) {
  if constexpr (!std::is_same_v<P, Packet>) {
    constexpr Index kSize = Eigen::internal::unpacket_traits<P>::size;
    if (rows >= kSize) {
      Tile<1, kCols, P>(scale, depth, a, lda, b, c, ldc);
      a += kSize;
      c += kSize;
      rows -= kSize;
    }
  }
  if constexpr (!std::is_same_v<P, Half<P>>) {
    return LastRows<kCols, Half<P>>(scale, rows, depth, a, lda, b, c, ldc);
  }
  for (Index i = 0; i < rows; ++i) {
    double sum[kCols] = {};
    for (Index k = 0; k < depth; ++k) {
      const double v = a[k * lda + i];
      for (int j = 0; j < kCols; ++j) {
        sum[j] += v * b.data[k * b.row + j * b.col];
      }
    }
    for (int j = 0; j < kCols; ++j) c[j * ldc + i] += scale * sum[j];
  }
}

template <int kCols>
EIGEN_ALWAYS_INLINE void TileRows(double scale, Index rows, Index depth,
                                  const double* a, Index lda, Factor b,
                                  double* c, Index ldc) {
  if (rows == kTileRows) {
    return Tile<kTilePackets, kCols>(scale, depth, a, lda, b, c, ldc);
  }
  const Index packets = rows / kWidth;
  if constexpr (kTilePackets > 3) {
    if (packets == 3) Tile<3, kCols>(scale, depth, a, lda, b, c, ldc);
  }
  if constexpr (kTilePackets > 2) {
    if (packets == 2) Tile<2, kCols>(scale, depth, a, lda, b, c, ldc);
  }
  if (packets == 1) Tile<1, kCols>(scale, depth, a, lda, b, c, ldc);
  const Index done = packets * kWidth;
  LastRows<kCols, Half<Packet>>(scale, rows - done, depth, a + done, lda, b,
                                c + done, ldc);
}

// One horizontal strip of the result, at most kTileRows high.
EIGEN_ALWAYS_INLINE void Strip(double scale, Index rows, Index cols,
                               Index depth, const double* a, Index lda,
                               Factor b, double* c, Index ldc) {
  Index j = 0;
  for (; j + kTileCols <= cols; j += kTileCols) {
    TileRows<kTileCols>(scale, rows, depth, a, lda,
                        {b.data + j * b.col, b.row, b.col}, c + j * ldc, ldc);
  }
  if constexpr (kTileCols > 4) {
    if (cols - j >= 4) {
      TileRows<4>(scale, rows, depth, a, lda,
                  {b.data + j * b.col, b.row, b.col}, c + j * ldc, ldc);
      j += 4;
    }
  }
  const Factor rest{b.data + j * b.col, b.row, b.col};
  c += j * ldc;
  if (cols - j == 3) TileRows<3>(scale, rows, depth, a, lda, rest, c, ldc);
  if (cols - j == 2) TileRows<2>(scale, rows, depth, a, lda, rest, c, ldc);
  if (cols - j == 1) TileRows<1>(scale, rows, depth, a, lda, rest, c, ldc);
}

// The part on and below the diagonal of the strip that starts at row `first`.
EIGEN_ALWAYS_INLINE void StripLower(double scale, Index first, Index rows,
                                    Index depth, const double* a, Index lda,
                                    Factor b, double* c, Index ldc) {
  Strip(scale, rows, first, depth, a, lda, b, c, ldc);
  c += first * ldc;
  b.data += first * b.col;
  double corner[kTileRows * kTileCols];
  for (Index j = 0; j < rows; j += kTileCols) {
    const Index cols = std::min(kTileCols, rows - j);
    if constexpr (kTileRows * kTileCols <= 64) {
      std::fill(corner, corner + kTileRows * kTileCols, 0.0);
    } else {  // Clearing all of a large tile costs more than a small product.
      for (Index q = 0; q < cols; ++q) {
        std::fill_n(corner + q * kTileRows, rows - j, 0.0);
      }
    }
    Strip(scale, rows - j, cols, depth, a + j, lda,
          {b.data + j * b.col, b.row, b.col}, corner, kTileRows);
    for (Index q = 0; q < cols; ++q) {
      double* column = c + j + (j + q) * ldc;
      for (Index i = q; i < rows - j; ++i)
        column[i] += corner[i + q * kTileRows];
    }
  }
}

// c += scale * a * b for whole matrices.
EIGEN_ALWAYS_INLINE void Product(double scale, Index rows, Index cols,
                                 Index depth, const double* a, Index lda,
                                 Factor b, double* c, Index ldc) {
  for (Index i = 0; i < rows; i += kTileRows) {
    Strip(scale, std::min(kTileRows, rows - i), cols, depth, a + i, lda, b,
          c + i, ldc);
  }
}
// The same for the lower triangle of a square result.
EIGEN_ALWAYS_INLINE void ProductLower(double scale, Index rows, Index depth,
                                      const double* a, Index lda, Factor b,
                                      double* c, Index ldc) {
  for (Index i = 0; i < rows; i += kTileRows) {
    StripLower(scale, i, std::min(kTileRows, rows - i), depth, a + i, lda, b,
               c + i, ldc);
  }
}

// c += the sum of value[k] * column index[k] of a. Holds c in registers.
template <int kPackets>
EIGEN_ALWAYS_INLINE void AddColumnsTile(Index count, const int* index,
                                        const double* value, const double* a,
                                        Index lda, double* c) {
  using namespace Eigen::internal;  // NOLINT: packet operations.
  Packet sum[kPackets];
  for (int i = 0; i < kPackets; ++i) sum[i] = ploadu<Packet>(c + i * kWidth);
  for (Index k = 0; k < count; ++k) {
    const double* column = a + index[k] * lda;
    const Packet v = pset1<Packet>(value[k]);
    for (int i = 0; i < kPackets; ++i) {
      sum[i] = pmadd(ploadu<Packet>(column + i * kWidth), v, sum[i]);
    }
  }
  for (int i = 0; i < kPackets; ++i) pstoreu(c + i * kWidth, sum[i]);
}
EIGEN_ALWAYS_INLINE void AddColumns(Index rows, Index count, const int* index,
                                    const double* value, const double* a,
                                    Index lda, double* c) {
  if (count == 0) return;
  Index i = 0;
  for (; i + 8 * kWidth <= rows; i += 8 * kWidth) {
    AddColumnsTile<8>(count, index, value, a + i, lda, c + i);
  }
  for (; i + 2 * kWidth <= rows; i += 2 * kWidth) {
    AddColumnsTile<2>(count, index, value, a + i, lda, c + i);
  }
  for (; i + kWidth <= rows; i += kWidth) {
    AddColumnsTile<1>(count, index, value, a + i, lda, c + i);
  }
  for (; i < rows; ++i) {
    for (Index k = 0; k < count; ++k) c[i] += value[k] * a[index[k] * lda + i];
  }
}

// y += scale * a * x.
EIGEN_ALWAYS_INLINE void Apply(double scale, Index rows, Index cols,
                               const double* a, Index lda, const double* x,
                               double* y) {
  for (Index i = 0; i < rows; i += kTileRows) {
    TileRows<1>(scale, std::min(kTileRows, rows - i), cols, a + i, lda,
                {x, 1, 0}, y + i, 0);
  }
}

// y += scale * a' * x, for kCols columns.
template <int kCols>
EIGEN_ALWAYS_INLINE void Dots(double scale, Index rows, const double* a,
                              Index lda, const double* x, double* y) {
  using namespace Eigen::internal;  // NOLINT: packet operations.
  Packet sum[kCols];
  for (int j = 0; j < kCols; ++j) sum[j] = pset1<Packet>(0.0);
  Index i = 0;
  for (; i + kWidth <= rows; i += kWidth) {
    const Packet v = ploadu<Packet>(x + i);
    for (int j = 0; j < kCols; ++j) {
      sum[j] = pmadd(ploadu<Packet>(a + j * lda + i), v, sum[j]);
    }
  }
  double last[kCols] = {};
  if constexpr (!std::is_same_v<Packet, Half<Packet>>) {
    constexpr Index kSize = unpacket_traits<Half<Packet>>::size;
    if (i + kSize <= rows) {
      const auto v = ploadu<Half<Packet>>(x + i);
      for (int j = 0; j < kCols; ++j) {
        last[j] = predux(pmul(ploadu<Half<Packet>>(a + j * lda + i), v));
      }
      i += kSize;
    }
  }
  // By rows: there are fewer than fill a packet, which the compiler does not
  // see. By columns, it would prepare for many.
  for (; i < rows; ++i) {
    for (int j = 0; j < kCols; ++j) last[j] += a[j * lda + i] * x[i];
  }
  for (int j = 0; j < kCols; ++j) y[j] += scale * (predux(sum[j]) + last[j]);
}
EIGEN_ALWAYS_INLINE void ApplyTransposed(double scale, Index rows, Index cols,
                                         const double* a, Index lda,
                                         const double* x, double* y) {
  Index j = 0;
  for (; j + 8 <= cols; j += 8) {
    Dots<8>(scale, rows, a + j * lda, lda, x, y + j);
  }
  for (; j + 4 <= cols; j += 4) {
    Dots<4>(scale, rows, a + j * lda, lda, x, y + j);
  }
  for (; j < cols; ++j) Dots<1>(scale, rows, a + j * lda, lda, x, y + j);
}

// See PanelCholesky in kernels.h.
EIGEN_ALWAYS_INLINE PivotStatus FactorPanel(Index n, Index cols, double* m,
                                            Index stride, const double* scale,
                                            double tolerance,
                                            double* smallest) {
  constexpr Index kBlock = 4;
  *smallest = kInfinity;
  for (Index first = 0; first < cols; first += kBlock) {
    const Index end = std::min(first + kBlock, cols);
    // Also changes entries above the diagonal, which nobody reads.
    if (first > 0) {
      Product(-1.0, n - first, end - first, first, m + first, stride,
              {m + first, stride, 1}, m + first + first * stride, stride);
    }
    for (Index j = first; j < end; ++j) {
      double* column = m + j * stride;
      for (Index k = first; k < j; ++k) {
        const double* other = m + k * stride;
        const double f = other[j];
        for (Index i = j; i < n; ++i) column[i] -= f * other[i];
      }
      const double pivot = column[j];
      if (!std::isfinite(pivot)) return PivotStatus::kNotFinite;
      if (!(pivot > tolerance * scale[j])) return PivotStatus::kNotPositive;
      *smallest = std::min(*smallest, pivot);
      const double inverse = 1.0 / std::sqrt(pivot);
      for (Index i = j; i < n; ++i) column[i] *= inverse;
    }
  }
  return PivotStatus::kOk;
}

}  // namespace talweg::riccati::tiles
