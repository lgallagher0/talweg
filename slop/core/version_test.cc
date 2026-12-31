#include "slop/core/version.h"

#include "gtest/gtest.h"

namespace slop {
namespace {

TEST(VersionTest, IsSet) { EXPECT_FALSE(Version().empty()); }

}  // namespace
}  // namespace slop
