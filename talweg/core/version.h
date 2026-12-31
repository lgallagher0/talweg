#pragma once

#include "absl/strings/string_view.h"

namespace talweg {

// The library version, as "major.minor.patch".
absl::string_view Version();

}  // namespace talweg
