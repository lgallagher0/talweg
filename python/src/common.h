// What all bindings share: errors, vectors, and classes made from a list of
// fields.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "nanobind/eigen/dense.h"
#include "nanobind/nanobind.h"
#include "nanobind/ndarray.h"
#include "nanobind/stl/map.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/shared_ptr.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/unique_ptr.h"
#include "nanobind/stl/variant.h"
#include "nanobind/stl/vector.h"
#include "talweg/core/types.h"

namespace talweg::python {

namespace nb = nanobind;
using namespace nb::literals;  // NOLINT: for "name"_a.

// Each binds one part of the interface. In the order they are called, since
// default arguments need the types before them.
void BindConfig(nb::module_& m);
void BindTerms(nb::module_& m);
void BindProblems(nb::module_& m);
void BindSolver(nb::module_& m);

// ---- Errors ----

inline void Check(const absl::Status& status) {
  if (status.ok()) return;
  const std::string message(status.message());
  if (absl::IsInvalidArgument(status)) throw nb::value_error(message.c_str());
  throw std::runtime_error(message);
}
template <typename T>
T Check(absl::StatusOr<T> value) {
  Check(value.status());
  return *std::move(value);
}

// ---- Vectors ----

// An argument that numpy.asarray turns into numbers: an array, a list, a CasADi
// DM, or a single number, which has size 1.
struct Vector {
  Eigen::VectorXd value;
  bool is_scalar = false;
};

// The entries of `source`, in the order of columns. Raises what numpy does.
inline nb::ndarray<const double, nb::f_contig, nb::device::cpu> AsArray(
    nb::handle source) {
  return nb::cast<nb::ndarray<const double, nb::f_contig, nb::device::cpu>>(
      nb::module_::import_("numpy").attr("asarray")(
          source, "dtype"_a = "float64", "order"_a = "F"));
}

// ---- Classes from lists of fields ----

template <typename T>
struct IsVariant : std::false_type {};
template <typename... Ts>
struct IsVariant<std::variant<Ts...>> : std::true_type {};

template <typename T>
std::string ClassName() {
  return nb::cast<std::string>(nb::type<T>().attr("__name__"));
}
template <typename... Ts>
std::string ClassNames(const std::variant<Ts...>&) {
  std::string names;
  ((names += (names.empty() ? "" : " | ") + ClassName<Ts>()), ...);
  return names;
}

// For type hints. Some types are also made from others.
enum class Use { kRead, kWrite };
template <typename T>
std::string TypeName(const T& value, Use use) {
  if constexpr (std::is_same_v<T, bool>) {
    return "bool";
  } else if constexpr (std::is_integral_v<T>) {
    return "int";
  } else if constexpr (std::is_floating_point_v<T>) {
    return "float";
  } else if constexpr (std::is_same_v<T, std::vector<double>>) {
    return use == Use::kRead ? "tuple[float, ...]"
                             : "collections.abc.Sequence[float]";
  } else if constexpr (std::is_same_v<T, std::map<std::string, double>>) {
    return "collections.abc.Mapping[str, float]";
  } else if constexpr (IsVariant<T>::value) {
    return ClassNames(value);
  } else if constexpr (std::is_class_v<T> && std::is_convertible_v<double, T>) {
    return ClassName<T>() + (use == Use::kRead ? "" : " | float");
  } else {
    return ClassName<T>();
  }
}

// What a field looks like in Python. Containers are read-only: they are copies,
// so a change to one would be lost.
template <typename T>
nb::object ToPython(const T& value) {
  if constexpr (std::is_same_v<T, std::vector<double>>) {
    return nb::tuple(nb::cast(value));
  } else if constexpr (std::is_same_v<T, std::map<std::string, double>>) {
    return nb::module_::import_("types").attr("MappingProxyType")(
        nb::cast(value));
  } else {
    return nb::cast(value, nb::rv_policy::copy);
  }
}

// As in the code that makes the value.
inline std::string Repr(nb::handle value) {
  if (nb::isinstance<nb::float_>(value) &&
      !std::isfinite(nb::cast<double>(value))) {
    return "float('" + std::string(nb::repr(value).c_str()) + "')";
  }
  // Enumerators.
  if (nb::hasattr(value, "name") && nb::hasattr(value, "value")) {
    return nb::cast<std::string>(value.type().attr("__name__")) + "." +
           nb::cast<std::string>(value.attr("name"));
  }
  return nb::repr(value).c_str();
}

// Sets fields from the arguments of a constructor, in order or by name.
template <typename S, typename Visit>
void SetFields(const char* name, Visit visit, S* s, const nb::args& args,
               const nb::kwargs& kwargs) {
  size_t next = 0, used = 0;
  visit(*s, [&](const char* key, auto& field) {
    const size_t i = next++;
    nb::object value;
    if (i < args.size()) value = args[i];
    if (kwargs.contains(key)) {
      if (value.is_valid()) {
        throw nb::type_error(
            (std::string(name) + ": " + key + " is given twice").c_str());
      }
      value = kwargs[key];
    }
    if (!value.is_valid()) return;
    ++used;
    if (!nb::try_cast(value, field)) {
      throw nb::type_error((std::string(name) + ": " + key + " has to be " +
                            TypeName(field, Use::kWrite) + ", not " +
                            Repr(value))
                               .c_str());
    }
  });
  if (used == args.size() + kwargs.size()) return;
  if (args.size() > next) {
    throw nb::type_error(
        (std::string(name) + " has only " + std::to_string(next) + " settings")
            .c_str());
  }
  for (auto [key, value] : kwargs) {
    bool known = false;
    visit(*s, [&](const char* field, auto&) {
      known |= nb::cast<std::string>(key) == field;
    });
    if (!known) {
      throw nb::type_error(
          (std::string(name) + " has no setting " + nb::cast<std::string>(key))
              .c_str());
    }
  }
}

template <typename S, typename Visit>
std::string ReprOf(const char* name, Visit visit, const S& s) {
  std::string text = std::string(name) + "(";
  visit(s, [&](const char* key, const auto& field) {
    if (text.back() != '(') text += ", ";
    text += std::string(key) + "=" + Repr(ToPython(field));
  });
  return text + ")";
}

// The constructor of a struct whose defaults are those of C++.
template <typename S, typename Visit>
std::string ConstructorSignature(Visit visit) {
  std::string text = "def __init__(self";
  const S defaults;
  visit(defaults, [&](const char* key, const auto& field) {
    text +=
        std::string(", ") + key + ": " + TypeName(field, Use::kWrite) + " = ";
    using T = std::decay_t<decltype(field)>;
    if constexpr (std::is_enum_v<T>) {
      // With its module, or the type hints would import the enumeration.
      text += "talweg._talweg." + Repr(ToPython(field));
    } else {
      text += std::is_arithmetic_v<T> ? Repr(ToPython(field)) : "...";
    }
  });
  return text + ") -> None";
}

template <typename S, typename Visit, typename Class>
void BindFields(Class& c, Visit visit, bool writable) {
  S sample;
  visit(sample, [&](const char* key, auto& field) {
    using T = std::decay_t<decltype(field)>;
    // Where the field is in the struct.
    const ptrdiff_t offset = reinterpret_cast<const char*>(&field) -
                             reinterpret_cast<const char*>(&sample);
    const std::string getter = std::string("def ") + key + "(self, /) -> " +
                               TypeName(field, Use::kRead);
    const auto get = [offset](const S& s) {
      return ToPython(*reinterpret_cast<const T*>(
          reinterpret_cast<const char*>(&s) + offset));
    };
    if (!writable) {
      c.def_prop_ro(key, get, nb::sig(getter.c_str()));
      return;
    }
    const std::string setter = std::string("def ") + key +
                               "(self, value: " + TypeName(field, Use::kWrite) +
                               ", /) -> None";
    c.def_prop_rw(
        key, get,
        [offset](S& s, const T& value) {
          *reinterpret_cast<T*>(reinterpret_cast<char*>(&s) + offset) = value;
        },
        nb::for_getter(nb::sig(getter.c_str())),
        nb::for_setter(nb::sig(setter.c_str())));
  });
}

// A struct of settings. `visit(s, v)` calls v(name, field) for each field.
template <typename S, typename Visit>
nb::class_<S> BindSettings(nb::module_& m, const char* name, Visit visit,
                           const char* doc) {
  nb::class_<S> c(m, name, doc);
  c.def(
      "__init__",
      [name, visit](S* self, nb::args args, nb::kwargs kwargs) {
        S s;
        SetFields(name, visit, &s, args, kwargs);
        new (self) S(std::move(s));
      },
      nb::sig(ConstructorSignature<S>(visit).c_str()));
  BindFields<S>(c, visit, /*writable=*/true);
  c.def("__repr__",
        [name, visit](const S& s) { return ReprOf(name, visit, s); });
  c.def("__copy__", [](const S& s) { return s; });
  c.def("__deepcopy__", [](const S& s, nb::handle) { return s; });
  return c;
}

// A struct of results.
template <typename S, typename Visit>
nb::class_<S> BindResults(nb::module_& m, const char* name, Visit visit,
                          const char* doc) {
  nb::class_<S> c(m, name, doc);
  BindFields<S>(c, visit, /*writable=*/false);
  c.def("__repr__",
        [name, visit](const S& s) { return ReprOf(name, visit, s); });
  return c;
}

}  // namespace talweg::python

namespace nanobind::detail {

template <>
struct type_caster<talweg::python::Vector> {
  NB_TYPE_CASTER(talweg::python::Vector, const_name("numpy.typing.ArrayLike"))

  bool from_python(handle source, uint32_t, cleanup_list*) noexcept {
    // numpy would make NaN of None and a number of "1".
    if (source.is_none() || isinstance<str>(source)) return false;
    try {
      const auto array = talweg::python::AsArray(source);
      size_t longest = 1;
      for (size_t i = 0; i < array.ndim(); ++i) {
        longest = std::max(longest, array.shape(i));
      }
      if (array.size() > longest) return false;  // A matrix.
      value.value = Eigen::Map<const Eigen::VectorXd>(
          array.data(), static_cast<Eigen::Index>(array.size()));
      value.is_scalar = array.ndim() == 0;
      return true;
    } catch (const std::exception&) {  // Not numbers.
      return false;
    }
  }
};

}  // namespace nanobind::detail
