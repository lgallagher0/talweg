#pragma once

#include "absl/strings/string_view.h"

namespace slop {

// The library version, as "major.minor.patch".
absl::string_view Version();

}  // namespace slop
