// A number that carries second derivatives, for Autodiff. Internal.

#pragma once

#include <cmath>
#include <limits>

#include "Eigen/Core"

namespace talweg::autodiff_internal {

// A value, its derivatives in N row directions and N column directions, and the
// second derivatives between them. Ceres's Jet holds first derivatives. A jet
// of jets would do for these, but neither numbers nor Eigen mix with it.
template <int N>
struct SecondOrder {
  using Vector = Eigen::Array<double, N, 1>;
  using Matrix = Eigen::Array<double, N, N>;

  double a = 0.0;
  Vector v = Vector::Zero();  // By row direction.
  Vector w = Vector::Zero();  // By column direction.
  Matrix h = Matrix::Zero();

  SecondOrder() = default;
  SecondOrder(double value) : a(value) {}  // NOLINT: implicit.
  SecondOrder(double a, const Vector& v, const Vector& w, const Matrix& h)
      : a(a), v(v), w(w), h(h) {}

  // g(x), given the value and first two derivatives of g.
  friend SecondOrder Chain(const SecondOrder& x, double g, double dg,
                           double ddg) {
    SecondOrder r(g, dg * x.v, dg * x.w, dg * x.h);
    for (int j = 0; j < N; ++j) r.h.col(j) += (ddg * x.w[j]) * x.v;
    return r;
  }
  // g(x, y), given the same.
  friend SecondOrder Chain(const SecondOrder& x, const SecondOrder& y, double g,
                           double gx, double gy, double gxx, double gxy,
                           double gyy) {
    SecondOrder r(g, gx * x.v + gy * y.v, gx * x.w + gy * y.w,
                  gx * x.h + gy * y.h);
    for (int j = 0; j < N; ++j) {
      r.h.col(j) += (gxx * x.w[j] + gxy * y.w[j]) * x.v +
                    (gxy * x.w[j] + gyy * y.w[j]) * y.v;
    }
    return r;
  }

  friend SecondOrder operator+(const SecondOrder& x) { return x; }
  friend SecondOrder operator-(const SecondOrder& x) {
    return {-x.a, -x.v, -x.w, -x.h};
  }
  friend SecondOrder operator+(const SecondOrder& x, const SecondOrder& y) {
    return {x.a + y.a, x.v + y.v, x.w + y.w, x.h + y.h};
  }
  friend SecondOrder operator+(const SecondOrder& x, double s) {
    return {x.a + s, x.v, x.w, x.h};
  }
  friend SecondOrder operator+(double s, const SecondOrder& x) { return x + s; }
  friend SecondOrder operator-(const SecondOrder& x, const SecondOrder& y) {
    return {x.a - y.a, x.v - y.v, x.w - y.w, x.h - y.h};
  }
  friend SecondOrder operator-(const SecondOrder& x, double s) {
    return {x.a - s, x.v, x.w, x.h};
  }
  friend SecondOrder operator-(double s, const SecondOrder& x) {
    return {s - x.a, -x.v, -x.w, -x.h};
  }
  friend SecondOrder operator*(const SecondOrder& x, const SecondOrder& y) {
    SecondOrder r(x.a * y.a, y.a * x.v + x.a * y.v, y.a * x.w + x.a * y.w,
                  y.a * x.h + x.a * y.h);
    for (int j = 0; j < N; ++j) r.h.col(j) += y.w[j] * x.v + x.w[j] * y.v;
    return r;
  }
  friend SecondOrder operator*(const SecondOrder& x, double s) {
    return {x.a * s, x.v * s, x.w * s, x.h * s};
  }
  friend SecondOrder operator*(double s, const SecondOrder& x) { return x * s; }
  friend SecondOrder operator/(double s, const SecondOrder& x) {
    const double inverse = 1.0 / x.a;
    const double g = s * inverse;
    return Chain(x, g, -g * inverse, 2.0 * g * inverse * inverse);
  }
  friend SecondOrder operator/(const SecondOrder& x, const SecondOrder& y) {
    return x * (1.0 / y);
  }
  friend SecondOrder operator/(const SecondOrder& x, double s) {
    return x * (1.0 / s);
  }

  template <typename S>
  SecondOrder& operator+=(const S& s) {
    return *this = *this + s;
  }
  template <typename S>
  SecondOrder& operator-=(const S& s) {
    return *this = *this - s;
  }
  template <typename S>
  SecondOrder& operator*=(const S& s) {
    return *this = *this * s;
  }
  template <typename S>
  SecondOrder& operator/=(const S& s) {
    return *this = *this / s;
  }

  // Comparisons look at values only, like those of ceres::Jet.
  friend bool operator<(const SecondOrder& x, const SecondOrder& y) {
    return x.a < y.a;
  }
  friend bool operator>(const SecondOrder& x, const SecondOrder& y) {
    return x.a > y.a;
  }
  friend bool operator<=(const SecondOrder& x, const SecondOrder& y) {
    return x.a <= y.a;
  }
  friend bool operator>=(const SecondOrder& x, const SecondOrder& y) {
    return x.a >= y.a;
  }
  friend bool operator==(const SecondOrder& x, const SecondOrder& y) {
    return x.a == y.a;
  }
  friend bool operator!=(const SecondOrder& x, const SecondOrder& y) {
    return x.a != y.a;
  }
  friend bool isfinite(const SecondOrder& x) { return std::isfinite(x.a); }
  friend bool isinf(const SecondOrder& x) { return std::isinf(x.a); }
  friend bool isnan(const SecondOrder& x) { return std::isnan(x.a); }
  friend bool isnormal(const SecondOrder& x) { return std::isnormal(x.a); }
  friend bool signbit(const SecondOrder& x) { return std::signbit(x.a); }
  friend int fpclassify(const SecondOrder& x) { return std::fpclassify(x.a); }

  friend SecondOrder abs(const SecondOrder& x) {
    return std::signbit(x.a) ? -x : x;
  }
  friend SecondOrder fabs(const SecondOrder& x) { return abs(x); }
  friend SecondOrder copysign(const SecondOrder& x, const SecondOrder& y) {
    return std::signbit(x.a) == std::signbit(y.a) ? x : -x;
  }
  friend SecondOrder floor(const SecondOrder& x) { return std::floor(x.a); }
  friend SecondOrder ceil(const SecondOrder& x) { return std::ceil(x.a); }
  // The mean at a tie, like that of ceres::Jet.
  friend SecondOrder fmax(const SecondOrder& x, const SecondOrder& y) {
    if (x.a == y.a) return 0.5 * (x + y);
    return x.a > y.a || std::isnan(y.a) ? x : y;
  }
  friend SecondOrder fmin(const SecondOrder& x, const SecondOrder& y) {
    if (x.a == y.a) return 0.5 * (x + y);
    return x.a < y.a || std::isnan(y.a) ? x : y;
  }

  friend SecondOrder sqrt(const SecondOrder& x) {
    const double g = std::sqrt(x.a);
    return Chain(x, g, 0.5 / g, -0.25 / (g * x.a));
  }
  friend SecondOrder cbrt(const SecondOrder& x) {
    const double g = std::cbrt(x.a);
    const double dg = 1.0 / (3.0 * g * g);
    return Chain(x, g, dg, -2.0 / 3.0 * dg / x.a);
  }
  friend SecondOrder exp(const SecondOrder& x) {
    const double g = std::exp(x.a);
    return Chain(x, g, g, g);
  }
  friend SecondOrder exp2(const SecondOrder& x) {
    const double g = std::exp2(x.a);
    const double c = std::log(2.0);
    return Chain(x, g, c * g, c * c * g);
  }
  friend SecondOrder expm1(const SecondOrder& x) {
    const double g = std::exp(x.a);
    return Chain(x, std::expm1(x.a), g, g);
  }
  friend SecondOrder log(const SecondOrder& x) {
    return Chain(x, std::log(x.a), 1.0 / x.a, -1.0 / (x.a * x.a));
  }
  friend SecondOrder log1p(const SecondOrder& x) {
    const double dg = 1.0 / (1.0 + x.a);
    return Chain(x, std::log1p(x.a), dg, -dg * dg);
  }
  friend SecondOrder log2(const SecondOrder& x) {
    return log(x) * (1.0 / std::log(2.0));
  }
  friend SecondOrder log10(const SecondOrder& x) {
    return log(x) * (1.0 / std::log(10.0));
  }

  friend SecondOrder sin(const SecondOrder& x) {
    const double s = std::sin(x.a);
    return Chain(x, s, std::cos(x.a), -s);
  }
  friend SecondOrder cos(const SecondOrder& x) {
    const double c = std::cos(x.a);
    return Chain(x, c, -std::sin(x.a), -c);
  }
  friend SecondOrder tan(const SecondOrder& x) {
    const double g = std::tan(x.a);
    const double dg = 1.0 + g * g;
    return Chain(x, g, dg, 2.0 * g * dg);
  }
  friend SecondOrder asin(const SecondOrder& x) {
    const double dg = 1.0 / std::sqrt(1.0 - x.a * x.a);
    return Chain(x, std::asin(x.a), dg, x.a * dg * dg * dg);
  }
  friend SecondOrder acos(const SecondOrder& x) {
    const double dg = -1.0 / std::sqrt(1.0 - x.a * x.a);
    return Chain(x, std::acos(x.a), dg, x.a * dg * dg * dg);
  }
  friend SecondOrder atan(const SecondOrder& x) {
    const double dg = 1.0 / (1.0 + x.a * x.a);
    return Chain(x, std::atan(x.a), dg, -2.0 * x.a * dg * dg);
  }
  friend SecondOrder sinh(const SecondOrder& x) {
    const double g = std::sinh(x.a);
    return Chain(x, g, std::cosh(x.a), g);
  }
  friend SecondOrder cosh(const SecondOrder& x) {
    const double g = std::cosh(x.a);
    return Chain(x, g, std::sinh(x.a), g);
  }
  friend SecondOrder tanh(const SecondOrder& x) {
    const double g = std::tanh(x.a);
    const double dg = 1.0 - g * g;
    return Chain(x, g, dg, -2.0 * g * dg);
  }
  friend SecondOrder erf(const SecondOrder& x) {
    const double dg = 2.0 / std::sqrt(M_PI) * std::exp(-x.a * x.a);
    return Chain(x, std::erf(x.a), dg, -2.0 * x.a * dg);
  }
  friend SecondOrder erfc(const SecondOrder& x) {
    const double dg = -2.0 / std::sqrt(M_PI) * std::exp(-x.a * x.a);
    return Chain(x, std::erfc(x.a), dg, -2.0 * x.a * dg);
  }

  friend SecondOrder atan2(const SecondOrder& y, const SecondOrder& x) {
    const double c = 1.0 / (x.a * x.a + y.a * y.a);
    const double gy = c * x.a;
    const double gx = -c * y.a;
    return Chain(y, x, std::atan2(y.a, x.a), gy, gx, 2.0 * gx * gy,
                 gx * gx - gy * gy, -2.0 * gx * gy);
  }
  friend SecondOrder hypot(const SecondOrder& x, const SecondOrder& y) {
    const double g = std::hypot(x.a, y.a);
    const double gx = x.a / g;
    const double gy = y.a / g;
    return Chain(x, y, g, gx, gy, gy * gy / g, -gx * gy / g, gx * gx / g);
  }
  friend SecondOrder hypot(const SecondOrder& x, const SecondOrder& y,
                           const SecondOrder& z) {
    return hypot(hypot(x, y), z);
  }
  friend SecondOrder norm(const SecondOrder& x) { return x * x; }
  friend SecondOrder fma(const SecondOrder& x, const SecondOrder& y,
                         const SecondOrder& z) {
    return x * y + z;
  }

  friend SecondOrder pow(const SecondOrder& x, double p) {
    // Without the tests, 0 * infinity would give NaN at x = 0.
    const double dg = p == 0.0 ? 0.0 : p * std::pow(x.a, p - 1.0);
    const double c = p * (p - 1.0);
    return Chain(x, std::pow(x.a, p), dg,
                 c == 0.0 ? 0.0 : c * std::pow(x.a, p - 2.0));
  }
  friend SecondOrder pow(double b, const SecondOrder& y) {
    return pow(SecondOrder(b), y);
  }
  friend SecondOrder pow(const SecondOrder& x, const SecondOrder& y) {
    if ((y.v == 0.0).all() && (y.w == 0.0).all() && (y.h == 0.0).all()) {
      return pow(x, y.a);
    }
    // The limit of x^y log(x) and its like is 0.
    if (x.a == 0.0 && y.a > 1.0) return pow(x, y.a);
    const double g = std::pow(x.a, y.a);
    const double slope = std::pow(x.a, y.a - 1.0);
    const double l = std::log(x.a);
    return Chain(x, y, g, y.a * slope, l * g,
                 y.a * (y.a - 1.0) * std::pow(x.a, y.a - 2.0),
                 slope * (1.0 + y.a * l), l * l * g);
  }
};

}  // namespace talweg::autodiff_internal

template <int N>
struct std::numeric_limits<talweg::autodiff_internal::SecondOrder<N>>
    : std::numeric_limits<double> {};

namespace Eigen {

template <int N>
struct NumTraits<talweg::autodiff_internal::SecondOrder<N>>
    : NumTraits<double> {
  using Real = talweg::autodiff_internal::SecondOrder<N>;
  using NonInteger = Real;
  using Nested = Real;
  enum {
    IsComplex = 0,
    IsInteger = 0,
    IsSigned = 1,
    RequireInitialization = 1,
    ReadCost = 1,
    AddCost = 10,
    MulCost = 30
  };
};
template <typename BinaryOp, int N>
struct ScalarBinaryOpTraits<talweg::autodiff_internal::SecondOrder<N>, double,
                            BinaryOp> {
  using ReturnType = talweg::autodiff_internal::SecondOrder<N>;
};
template <typename BinaryOp, int N>
struct ScalarBinaryOpTraits<double, talweg::autodiff_internal::SecondOrder<N>,
                            BinaryOp> {
  using ReturnType = talweg::autodiff_internal::SecondOrder<N>;
};

}  // namespace Eigen
