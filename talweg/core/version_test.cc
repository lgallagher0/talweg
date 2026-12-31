#include "talweg/core/version.h"

#include "gtest/gtest.h"

namespace talweg {
namespace {

TEST(VersionTest, IsSet) { EXPECT_FALSE(Version().empty()); }

}  // namespace
}  // namespace talweg
