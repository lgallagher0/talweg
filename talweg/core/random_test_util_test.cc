#include "talweg/core/random_test_util.h"

#include <random>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace talweg {
namespace {

using ::testing::DoubleNear;
using ::testing::ElementsAre;

// What libc++ gives, so that no platform or change moves the tests to other
// problems.
TEST(RandomTestUtilTest, KnownValues) {
  std::mt19937 random(7);
  Normal normal;
  const UniformReal uniform;
  const UniformInt<int> integer(0, 99);
  std::vector<double> values;
  for (int i = 0; i < 2; ++i) {
    values.push_back(normal(random));
    values.push_back(uniform(random));
    values.push_back(integer(random));
  }
  EXPECT_THAT(values, ElementsAre(DoubleNear(-1.0846691555199397, 1e-14),
                                  DoubleNear(0.97822289621420422, 1e-14), 23,
                                  DoubleNear(-0.72014440925347456, 1e-14),
                                  DoubleNear(0.97798951632706099, 1e-14), 57));
}

#ifdef _LIBCPP_VERSION
TEST(RandomTestUtilTest, AgreesWithLibcxx) {
  std::mt19937 a(3), b(3);
  Normal normal(1.0, 2.0);
  std::normal_distribution<double> std_normal(1.0, 2.0);
  for (int i = 0; i < 1000; ++i) {
    EXPECT_NEAR(normal(a), std_normal(b), 1e-12);
    EXPECT_NEAR(UniformReal(-1.0, 3.0)(a),
                std::uniform_real_distribution<double>(-1.0, 3.0)(b), 1e-14);
    const int high = i % 40;
    EXPECT_EQ(UniformInt<int>(-3, high)(a),
              std::uniform_int_distribution<int>(-3, high)(b));
    EXPECT_EQ(UniformInt<long>(0, high)(a),
              std::uniform_int_distribution<long>(0, high)(b));
    EXPECT_EQ(UniformReal()(a) < 0.3, std::bernoulli_distribution(0.3)(b));
  }
}
#endif

}  // namespace
}  // namespace talweg
