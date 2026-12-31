// Random numbers for tests. The standard fixes the numbers of std::mt19937, but
// not what its distributions make of them, so with those each standard library
// would test other problems. These give the same on all of them, up to
// roundoff. They follow the algorithms of libc++.

#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>

namespace talweg {

// The generator every randomized test starts from. TALWEG_TEST_SEED=k, with
// k > 0, moves all tests to other problems, to look for failures that the usual
// ones do not show.
inline std::mt19937 SeededRandom(unsigned seed) {
  const char* shift = std::getenv("TALWEG_TEST_SEED");
  if (shift != nullptr) {
    seed += 1000003u * static_cast<unsigned>(std::atoi(shift));
  }
  return std::mt19937(seed);
}

// In [low, high).
class UniformReal {
 public:
  explicit UniformReal(double low = 0.0, double high = 1.0)
      : low_(low), range_(high - low) {}
  double operator()(std::mt19937& random) const {
    const double small = static_cast<double>(random());
    const double large = static_cast<double>(random());
    return range_ * ((small + large * 0x1p32) * 0x1p-64) + low_;
  }

 private:
  double low_;
  double range_;
};

// In [low, high], with high - low < 2^32 - 1.
template <typename Int>
class UniformInt {
 public:
  UniformInt(Int low, Int high)
      : low_(low), count_(static_cast<uint32_t>(high - low) + 1) {}
  Int operator()(std::mt19937& random) const {
    if (count_ == 1) return low_;
    const uint32_t mask = std::bit_ceil(count_) - 1;
    uint32_t value;
    do {
      value = static_cast<uint32_t>(random()) & mask;
    } while (value >= count_);
    return low_ + static_cast<Int>(value);
  }

 private:
  Int low_;
  uint32_t count_;
};

// Marsaglia's polar method. It makes two values at a time and keeps the second.
class Normal {
 public:
  explicit Normal(double mean = 0.0, double deviation = 1.0)
      : mean_(mean), deviation_(deviation) {}
  double operator()(std::mt19937& random) {
    if (has_next_) {
      has_next_ = false;
      return next_ * deviation_ + mean_;
    }
    const UniformReal uniform(-1.0, 1.0);
    double u, v, s;
    do {
      u = uniform(random);
      v = uniform(random);
      s = u * u + v * v;
    } while (s > 1.0 || s == 0.0);
    const double factor = std::sqrt(-2.0 * std::log(s) / s);
    next_ = v * factor;
    has_next_ = true;
    return u * factor * deviation_ + mean_;
  }

 private:
  double mean_;
  double deviation_;
  double next_ = 0.0;
  bool has_next_ = false;
};

}  // namespace talweg
