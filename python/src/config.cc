// Classes for every option and setting, made by the visitor that also writes
// configs as text. A setting that is new in C++ appears here by itself.

#include "python/src/config.h"

#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include "slop/solver/config_visit.h"
#include "slop/solver/presets.h"

namespace slop::python {
namespace {

constexpr auto kVisit = [](auto& s, auto&& v) { config_internal::Visit(s, v); };

// ---- Enumerations ----

template <typename E>
constexpr char kEnumName[] = "";
template <>
constexpr char kEnumName<HessianFallback>[] = "HessianFallback";
template <>
constexpr char kEnumName<SecantUpdate>[] = "SecantUpdate";
template <>
constexpr char kEnumName<LdlBackend>[] = "LdlBackend";
template <>
constexpr char kEnumName<CholeskyBackend>[] = "CholeskyBackend";
template <>
constexpr char kEnumName<QpBackendType>[] = "QpBackendType";

template <typename E>
void BindEnum(nb::module_& m) {
  static_assert(kEnumName<E>[0] != '\0', "name it above");
  if (nb::type<E>().is_valid()) return;
  nb::enum_<E> e(m, kEnumName<E>);
  int value = 0;
  for (std::string_view name : config_internal::EnumNames(E())) {
    e.value(std::string(name).c_str(), static_cast<E>(value++));
  }
}

// ---- Options ----

template <typename S>
void BindOption(nb::module_& m, const char* name, const char* doc) {
  if (nb::type<S>().is_valid()) return;  // Exact, for one, has several uses.
  S s;
  kVisit(s, [&](const char*, auto& setting) {
    using T = std::decay_t<decltype(setting)>;
    if constexpr (std::is_enum_v<T>) BindEnum<T>(m);
  });
  auto c = BindSettings<S>(m, name, kVisit, doc);
  c.def(
      "__eq__",
      [](const S& a, nb::handle b) {
        return nb::isinstance<S>(b) && a == nb::cast<const S&>(b);
      },
      "other"_a.none());
  c.attr("__hash__") = nb::none();  // Options can change.
}

template <typename... Ts>
void BindOptions(nb::module_& m, const std::variant<Ts...>&) {
  (BindOption<Ts>(m, config_internal::Name<Ts>::kValue,
                  "An option of SolverConfig. See slop/solver/config.h."),
   ...);
}

}  // namespace

// ---- The config ----

Config::Config(const SolverConfig& config) {
  kVisit(config, [&](const char*, const auto& field) {
    fields.push_back(ToPython(field));
  });
}

SolverConfig Config::Get() const {
  SolverConfig config;
  size_t i = 0;
  kVisit(config, [&](const char*, auto& field) {
    field = nb::cast<std::decay_t<decltype(field)>>(fields[i++]);
  });
  return config;
}

namespace {

void BindSolverConfig(nb::module_& m) {
  nb::class_<Config> c(
      m, "SolverConfig",
      "Every algorithm choice. Start from one of slop.presets, and change "
      "parts:\n\n"
      "    config = slop.presets.InteriorPoint()\n"
      "    config.tolerances.primal = 1e-8\n"
      "    config.inequalities = slop.Barrier(mu0=0.01)\n\n"
      "print(config) shows all settings, as text that ConfigFromText reads. "
      "slop/solver/config.h explains each.");
  c.def(
      "__init__",
      [](Config* self, nb::args args, nb::kwargs kwargs) {
        SolverConfig config;
        SetFields("SolverConfig", kVisit, &config, args, kwargs);
        new (self) Config(config);
      },
      nb::sig(ConstructorSignature<SolverConfig>(kVisit).c_str()));
  size_t next = 0;
  SolverConfig sample;
  kVisit(sample, [&](const char* key, auto& field) {
    using T = std::decay_t<decltype(field)>;
    const std::string name = std::string("def ") + key;
    const std::string type = TypeName(field, Use::kWrite);
    c.def_prop_rw(
        key, [i = next](const Config& self) { return self.fields[i]; },
        [i = next](Config& self, const T& value) {
          self.fields[i] = ToPython(value);
        },
        nb::for_getter(nb::sig((name + "(self, /) -> " + type).c_str())),
        nb::for_setter(nb::sig(
            (name + "(self, value: " + type + ", /) -> None").c_str())));
    ++next;
  });
  const auto to_text = [](const Config& self) { return ToText(self.Get()); };
  const auto copy = [](const Config& self) { return Config(self.Get()); };
  c.def("__repr__", to_text);
  c.def(
      "__eq__",
      [](const Config& self, nb::handle other) {
        return nb::isinstance<Config>(other) &&
               self.Get() == nb::cast<const Config&>(other).Get();
      },
      "other"_a.none());
  c.attr("__hash__") = nb::none();
  c.def("__copy__", copy);
  c.def("__deepcopy__",
        [copy](const Config& self, nb::handle) { return copy(self); });
  // Pickling, so that configs can be sent to other processes.
  c.def("__getstate__", to_text);
  c.def("__setstate__", [](Config& self, const std::string& text) {
    new (&self) Config(Check(ConfigFromText(text)));
  });

  m.def("ToText", to_text, "config"_a,
        "Lines of \"field.setting: value\". Round trips exactly.");
  m.def(
      "ConfigFromText",
      [](const std::string& text) {
        return Config(Check(ConfigFromText(text)));
      },
      "text"_a, "What is left out keeps its default.");
}

void BindPresets(nb::module_& m) {
  nb::module_ presets =
      m.def_submodule("presets",
                      "Combinations that are benchmarked and recommended. "
                      "slop/solver/presets.h says more.");
  const auto add = [&](const char* name, SolverConfig (*preset)(),
                       const char* doc) {
    presets.def(name, [preset] { return Config(preset()); }, doc);
  };
  add("Newton", &presets::Newton, "A baseline. No inequalities or bounds.");
  add("InteriorPoint", &presets::InteriorPoint,
      "Like IPOPT and FATROP. For any problem, and the most dependable.");
  add("LevenbergMarquardt", &presets::LevenbergMarquardt,
      "Like Ceres, for least squares. Takes constraints.");
  add("ProximalAl", &presets::ProximalAl, "Like ProxDDP in Aligator.");
  add("FilterSqp", &presets::FilterSqp, "SQP with a filter.");
  add("FunnelSqp", &presets::FunnelSqp, "SQP with a funnel.");
  add("Slp", &presets::Slp, "For solutions at a vertex. Needs HiGHS.");
  add("Slqp", &presets::Slqp,
      "An LP, then a step with curvature. Needs HiGHS.");
  add("Ddp", &presets::Ddp, "DDP. Needs an OcpProblem.");
}

}  // namespace

void BindConfig(nb::module_& m) {
  const SolverConfig sample;
  kVisit(sample, [&](const char*, const auto& field) {
    using T = std::decay_t<decltype(field)>;
    if constexpr (IsVariant<T>::value) {
      BindOptions(m, field);
    } else if constexpr (std::is_same_v<T, Tolerances>) {
      BindOption<T>(m, "Tolerances", "When to stop. See slop/solver/config.h.");
    }
  });
  BindSolverConfig(m);
  BindPresets(m);
}

}  // namespace slop::python
