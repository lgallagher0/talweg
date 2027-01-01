// Configs as text. The visitor in config_visit.h lists the settings of every
// type; writing and reading both go through it.

#include <charconv>
#include <cmath>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/strip.h"
#include "slop/solver/config.h"
#include "slop/solver/config_visit.h"

namespace slop {
namespace {

using config_internal::EnumNames;
using config_internal::Name;
using config_internal::Visit;

template <typename T>
struct IsVariant : std::false_type {};
template <typename... Ts>
struct IsVariant<std::variant<Ts...>> : std::true_type {};

using ConstraintSizes = std::map<std::string, double>;

// ---- Writing ----

// The shortest text that reads back as the same number, in any locale.
std::string ToText(double value) {
  if (std::isinf(value)) return value > 0.0 ? "inf" : "-inf";
  std::string text;
  for (int digits = 6; digits <= 17; ++digits) {
    char buffer[32];
    const auto [end, error] = std::to_chars(buffer, std::end(buffer), value,
                                            std::chars_format::general, digits);
    text.assign(buffer, end);
    double back = 0.0;
    if (absl::SimpleAtod(text, &back) && back == value) break;
  }
  return text;
}

struct Writer {
  std::string prefix;
  std::string& out;

  void Line(std::string_view key, std::string_view value) const {
    absl::StrAppend(&out, prefix, key, ":", value.empty() ? "" : " ", value,
                    "\n");
  }

  template <typename T>
  void operator()(std::string_view key, const T& value) const {
    if constexpr (IsVariant<T>::value) {
      std::visit(
          [&](const auto& choice) {
            Line(key, Name<std::decay_t<decltype(choice)>>::kValue);
            Visit(choice, Writer{absl::StrCat(prefix, key, "."), out});
          },
          value);
    } else if constexpr (std::is_same_v<T, bool>) {
      Line(key, value ? "true" : "false");
    } else if constexpr (std::is_same_v<T, int>) {
      Line(key, absl::StrCat(value));
    } else if constexpr (std::is_same_v<T, double>) {
      Line(key, ToText(value));
    } else if constexpr (std::is_enum_v<T>) {
      Line(key, EnumNames(value)[static_cast<int>(value)]);
    } else if constexpr (std::is_same_v<T, ConstraintSizes>) {
      for (const auto& [name, size] : value) {
        Line(absl::StrCat(key, ".", absl::CEscape(name)), ToText(size));
      }
    } else if constexpr (std::is_same_v<T, std::vector<double>>) {
      Line(key, absl::StrJoin(value, " ", [](std::string* text, double size) {
             absl::StrAppend(text, ToText(size));
           }));
    } else {
      Visit(value, Writer{absl::StrCat(prefix, key, "."), out});
    }
  }
};

// ---- Reading ----

using Lines = std::map<std::string, std::string, std::less<>>;

// Moves settings out of `lines`, so that what is left is unknown. Settings
// without a line keep their value.
struct Reader {
  std::string prefix;
  Lines& lines;
  absl::Status& status;

  void Fail(std::string_view key, std::string_view value,
            std::string_view expected) const {
    if (!status.ok()) return;
    status = absl::InvalidArgumentError(absl::StrCat(
        prefix, key, ": expected ", expected, ", got \"", value, "\""));
  }

  template <typename T, size_t kIndex = 0>
  bool Choose(std::string_view name, T* value) const {
    if constexpr (kIndex == std::variant_size_v<T>) {
      return false;
    } else {
      using Choice = std::variant_alternative_t<kIndex, T>;
      if (name != Name<Choice>::kValue) {
        return Choose<T, kIndex + 1>(name, value);
      }
      if (value->index() != kIndex) *value = Choice();
      return true;
    }
  }

  template <typename... Ts>
  static std::string Choices(const std::variant<Ts...>&) {
    return absl::StrJoin({std::string_view(Name<Ts>::kValue)...}, " or ");
  }

  template <typename T>
  void operator()(std::string_view key, T& value) const {
    if constexpr (std::is_same_v<T, ConstraintSizes>) {
      ReadSizes(absl::StrCat(prefix, key, "."), &value);
      return;
    } else if constexpr (std::is_same_v<T, Tolerances>) {
      Visit(value, Reader{absl::StrCat(prefix, key, "."), lines, status});
      return;
    } else {
      const auto found = lines.find(absl::StrCat(prefix, key));
      if (found != lines.end()) {
        Parse(key, found->second, &value);
        lines.erase(found);
      }
      if constexpr (IsVariant<T>::value) {
        std::visit(
            [&](auto& choice) {
              Visit(choice,
                    Reader{absl::StrCat(prefix, key, "."), lines, status});
            },
            value);
      }
    }
  }

  template <typename T>
  void Parse(std::string_view key, const std::string& text, T* value) const {
    if constexpr (IsVariant<T>::value) {
      if (!Choose(text, value)) Fail(key, text, Choices(*value));
    } else if constexpr (std::is_same_v<T, bool>) {
      if (text != "true" && text != "false") Fail(key, text, "true or false");
      *value = text == "true";
    } else if constexpr (std::is_same_v<T, int>) {
      if (!absl::SimpleAtoi(text, value)) Fail(key, text, "an integer");
    } else if constexpr (std::is_same_v<T, double>) {
      if (!absl::SimpleAtod(text, value)) Fail(key, text, "a number");
    } else if constexpr (std::is_enum_v<T>) {
      const std::vector<std::string_view> names = EnumNames(*value);
      for (size_t i = 0; i < names.size(); ++i) {
        if (names[i] == text) {
          *value = static_cast<T>(i);
          return;
        }
      }
      Fail(key, text, absl::StrJoin(names, " or "));
    } else {
      static_assert(std::is_same_v<T, std::vector<double>>);
      value->clear();
      for (std::string_view part :
           absl::StrSplit(text, ' ', absl::SkipEmpty())) {
        if (!absl::SimpleAtod(part, &value->emplace_back())) {
          Fail(key, text, "numbers");
        }
      }
    }
  }

  void ReadSizes(const std::string& start, ConstraintSizes* sizes) const {
    auto line = lines.lower_bound(start);
    while (line != lines.end() && absl::StartsWith(line->first, start)) {
      std::string name;
      double size = 0.0;
      if (!absl::CUnescape(line->first.substr(start.size()), &name) ||
          !absl::SimpleAtod(line->second, &size)) {
        Fail("constraints", line->second, "a number");
      }
      (*sizes)[name] = size;
      line = lines.erase(line);
    }
  }
};

}  // namespace

std::string ToText(const SolverConfig& config) {
  std::string out;
  Visit(config, Writer{"", out});
  return out;
}

absl::StatusOr<SolverConfig> ConfigFromText(const std::string& text) {
  Lines lines;
  for (std::string_view line : absl::StrSplit(text, '\n')) {
    line = absl::StripAsciiWhitespace(line);
    if (line.empty() || line[0] == '#') continue;
    // Names of constraints may contain colons, but no value does.
    const size_t colon = line.rfind(':');
    if (colon == std::string_view::npos) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Expected \"field.setting: value\", got \"", line, "\""));
    }
    const std::string key(line.substr(0, colon));
    const std::string value(absl::StripAsciiWhitespace(line.substr(colon + 1)));
    if (!lines.emplace(key, value).second) {
      return absl::InvalidArgumentError(absl::StrCat(key, " is set twice"));
    }
  }
  SolverConfig config;
  absl::Status status;
  Visit(config, Reader{"", lines, status});
  if (!status.ok()) return status;
  if (!lines.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        lines.begin()->first, " is not a setting of the chosen options"));
  }
  return config;
}

}  // namespace slop
