// Bounds, losses, manifolds, builders, phases, problems and trajectories.

#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/strings/str_cat.h"
#include "python/src/common.h"
#include "python/src/terms.h"
#include "python/src/trajectory.h"
#include "slop/problem/bounds.h"
#include "slop/problem/check_derivatives.h"
#include "slop/problem/loss.h"
#include "slop/problem/manifold.h"
#include "slop/problem/nlp_builder.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/phase.h"
#include "slop/problem/stage_builder.h"

// These hold vectors of unique_ptr, which claim that they can be copied.
namespace nanobind::detail {
template <>
struct is_copy_constructible<slop::StageBuilder> : std::false_type {};
template <>
struct is_copy_constructible<slop::Phase> : std::false_type {};
template <>
struct is_copy_constructible<slop::OcpProblem> : std::false_type {};
}  // namespace nanobind::detail

namespace slop::python {
namespace {

using ManifoldPtr = std::shared_ptr<const Manifold>;

// ---- Bounds, losses and penalties ----

BoundValue ToBound(const Vector& v) {
  if (v.is_scalar) return BoundValue(v.value[0]);
  return BoundValue(v.value);
}
// An array is a copy, so it is read-only: a change would be lost.
nb::object ToPython(const BoundValue& bound) {
  const Eigen::VectorXd value = bound.Expand(1);
  if (bound.is_scalar()) return nb::cast(value[0]);
  nb::object array = nb::cast(value);
  array.attr("setflags")("write"_a = false);
  return array;
}

// All but CustomLoss, which only C++ can define.
using PythonLoss = std::variant<LeastSquares, Huber, Cauchy, Tukey>;
static_assert(std::variant_size_v<Loss> == std::variant_size_v<PythonLoss> + 1);
Loss ToLoss(const PythonLoss& loss) {
  return std::visit([](const auto& l) { return Loss(l); }, loss);
}

void BindBounds(nb::module_& m) {
  nb::class_<Bounds>(m, "Bounds",
                     "lower <= value <= upper. Each is one number for all "
                     "entries, or one for each.")
      .def(
          "__init__",
          [](Bounds* self, const Vector& lower, const Vector& upper) {
            new (self) Bounds{ToBound(lower), ToBound(upper)};
          },
          "lower"_a = -kInfinity, "upper"_a = kInfinity)
      .def_prop_ro("lower", [](const Bounds& b) { return ToPython(b.lower); })
      .def_prop_ro("upper", [](const Bounds& b) { return ToPython(b.upper); })
      .def("__repr__", [](const Bounds& b) {
        return absl::StrCat(
            "Bounds(lower=", nb::repr(ToPython(b.lower)).c_str(),
            ", upper=", nb::repr(ToPython(b.upper)).c_str(), ")");
      });
  m.def(
      "Equal", [](const Vector& value) { return Equal(ToBound(value)); },
      "value"_a, "Bounds that make an equation.");

  const auto with_delta = [](auto& s, auto&& v) {
    auto& [delta, weight] = s;
    v("delta", delta);
    v("weight", weight);
  };
  const auto with_weight = [](auto& s, auto&& v) {
    auto& [weight] = s;
    v("weight", weight);
  };
  // As in slop/problem/loss.h.
  BindSettings<LeastSquares>(m, "LeastSquares", with_weight,
                             "A loss: rho(s) = s, where s = |r|^2.");
  BindSettings<Huber>(
      m, "Huber", with_delta,
      "A loss: rho(s) = s if s <= d^2, else 2 d sqrt(s) - d^2.");
  BindSettings<Cauchy>(m, "Cauchy", with_delta,
                       "A loss: rho(s) = d^2 log(1 + s / d^2).");
  BindSettings<Tukey>(m, "Tukey", with_delta,
                      "A loss: rho(s) = d^2 / 3 * (1 - (1 - s / d^2)^3) if s "
                      "<= d^2, else d^2 / 3.");
  BindSettings<L1Penalty>(m, "L1Penalty", with_weight,
                          "Makes a constraint soft: weight * |violation|.");
  BindSettings<L2Penalty>(m, "L2Penalty", with_weight,
                          "Makes a constraint soft: weight / 2 * violation^2.");
}

// ---- Manifolds ----

void CheckSize(const Vector& v, Index size) {
  if (v.value.size() == size) return;
  throw nb::value_error(
      absl::StrCat("expected ", size, " entries, got ", v.value.size())
          .c_str());
}

void BindManifolds(nb::module_& m) {
  nb::class_<Manifold>(m, "Manifold",
                       "Where a state or a block of variables lives.")
      .def("point_size", &Manifold::point_size)
      .def("tangent_size", &Manifold::tangent_size)
      .def(
          "Integrate",
          [](const Manifold& self, const Vector& x, const Vector& dx) {
            CheckSize(x, self.point_size());
            CheckSize(dx, self.tangent_size());
            Eigen::VectorXd result(self.point_size());
            self.Integrate(x.value, dx.value, result);
            return result;
          },
          "x"_a, "dx"_a, "The point x (+) dx.")
      .def(
          "Difference",
          [](const Manifold& self, const Vector& from, const Vector& to) {
            CheckSize(from, self.point_size());
            CheckSize(to, self.point_size());
            Eigen::VectorXd dx(self.tangent_size());
            self.Difference(from.value, to.value, dx);
            return dx;
          },
          "start"_a, "end"_a, "The dx for which start (+) dx = end.");
  const auto check = [](Index size) {
    if (size < 0) throw nb::value_error("size must not be negative");
  };
  m.def(
      "Euclidean",
      [check](Index size) {
        check(size);
        return Euclidean(size);
      },
      "size"_a, "Ordinary vectors.");
  m.def(
      "Constant",
      [check](Index size) {
        check(size);
        return Constant(size);
      },
      "size"_a, "Points that cannot move.");
  m.def("UnitQuaternion", &UnitQuaternion,
        "Orientations, stored (x, y, z, w). A step is a rotation vector in the "
        "body frame.");
  m.def(
      "Product",
      [](std::vector<ManifoldPtr> parts) {
        for (const ManifoldPtr& part : parts) {
          if (part == nullptr) throw nb::type_error("a part is None");
        }
        return Product(std::move(parts));
      },
      "parts"_a,
      "Points of the parts, one after the other. A floating-base robot is "
      "Product([Euclidean(3), UnitQuaternion(), Euclidean(n)]).");
}

// ---- Nonlinear programs ----

void BindNlps(nb::module_& m) {
  nb::class_<BlockId>(m, "BlockId", "A block of variables of an NlpBuilder.")
      .def_ro("index", &BlockId::index)
      .def_ro("start", &BlockId::start)
      .def_ro("size", &BlockId::size)
      .def(
          "In",
          [](const BlockId& b, nb::handle x) {
            if (!nb::ndarray_check(x)) {
              throw nb::type_error("x has to be an array");
            }
            return nb::object(x[nb::slice(b.start, b.start + b.size)]);
          },
          "x"_a,
          nb::sig("def In(self, x: numpy.typing.NDArray) -> "
                  "numpy.typing.NDArray"),
          "This block's part of x, as a view: point.In(solution.x).");
  nb::class_<Nlp>(m, "Nlp", "A problem from NlpBuilder or AsNlp.")
      .def("Validate", [](const Nlp& self) { Check(self.Validate()); });

  nb::class_<NlpBuilder>(
      m, "NlpBuilder",
      "Assembles a nonlinear program or least squares problem from terms on "
      "blocks of variables. Mistakes are reported by Solver.Create.")
      .def(nb::init<>())
      .def(
          "AddVariables",
          [](NlpBuilder& self, Index size, const Bounds& bounds) {
            if (size < 0) throw nb::value_error("size must not be negative");
            return self.AddVariables(size, bounds);
          },
          "size"_a, "bounds"_a = Bounds())
      .def(
          "AddVariables",
          [](NlpBuilder& self, ManifoldPtr manifold, const Bounds& bounds) {
            return self.AddVariables(std::move(manifold), bounds);
          },
          "manifold"_a, "bounds"_a = Bounds())
      .def(
          "AddObjective",
          [](NlpBuilder& self, const std::string& name, const Term& f,
             const std::vector<BlockId>& blocks) {
            self.AddObjective(name, f.ForBlocks(name), blocks);
          },
          "name"_a, "f"_a, "blocks"_a, "A term of size 1.")
      .def(
          "AddResidual",
          [](NlpBuilder& self, const std::string& name, const Term& r,
             const PythonLoss& loss, const std::vector<BlockId>& blocks) {
            self.AddResidual(name, r.ForBlocks(name), ToLoss(loss), blocks);
          },
          "name"_a, "r"_a, "loss"_a, "blocks"_a,
          "Adds 1/2 * weight * rho(|r|^2) to the objective.")
      .def(
          "AddConstraint",
          [](NlpBuilder& self, const std::string& name, const Term& c,
             const Bounds& bounds, const std::vector<BlockId>& blocks,
             const std::optional<Penalty>& soft) {
            self.AddConstraint(name, c.ForBlocks(name), bounds, blocks, soft);
          },
          "name"_a, "c"_a, "bounds"_a, "blocks"_a, "soft"_a = nb::none())
      .def("Build", &NlpBuilder::Build);
}

// ---- Control problems ----

// What StageBuilder and Phase have in common.
template <typename B>
void BindStageTerms(nb::class_<B>& c) {
  c.def(
       "__init__",
       [](B* self, ManifoldPtr state, Index num_controls,
          Index num_parameters) {
         new (self) B(std::move(state), num_controls, num_parameters);
       },
       "state"_a, "num_controls"_a, "num_parameters"_a = 0)
      .def(
          "AddResidual",
          [](B& self, const std::string& name, const Term& residual,
             const PythonLoss& loss) {
            self.AddResidual(name, residual.ForStage(name), ToLoss(loss));
          },
          "name"_a, "residual"_a, "loss"_a = LeastSquares())
      .def(
          "AddCost",
          [](B& self, const std::string& name, const Term& cost) {
            self.AddCost(name, cost.ForStage(name));
          },
          "name"_a, "cost"_a, "A term of size 1.")
      .def(
          "AddConstraint",
          [](B& self, const std::string& name, const Term& constraint,
             const Bounds& bounds, const std::optional<Penalty>& soft) {
            self.AddConstraint(name, constraint.ForStage(name), bounds, soft);
          },
          "name"_a, "constraint"_a, "bounds"_a, "soft"_a = nb::none())
      .def("SetStateBounds", &B::SetStateBounds, "bounds"_a)
      .def("SetControlBounds", &B::SetControlBounds, "bounds"_a);
}

void BindControlProblems(nb::module_& m) {
  nb::class_<Stage>(m, "Stage", "One time step, from a StageBuilder.")
      .def("Validate", [](const Stage& self) { Check(self.Validate()); });

  nb::class_<StageBuilder> stage(
      m, "StageBuilder",
      "Assembles one time step of a control problem from terms. Mistakes are "
      "reported by Solver.Create.");
  BindStageTerms(stage);
  stage
      .def(
          "SetDynamics",
          [](StageBuilder& self, const Term& dynamics, ManifoldPtr next_state) {
            self.SetDynamics(dynamics.ForStage("dynamics"),
                             std::move(next_state));
          },
          "dynamics"_a, "next_state"_a = nb::none(),
          "The next state, as a function of this one. See Integrate for "
          "differential equations.")
      .def("Build", &StageBuilder::Build);

  nb::class_<Phase> phase(
      m, "Phase",
      "A motion described in continuous time, cut into stages. Costs count per "
      "unit of time. The end of the phase belongs to the stage after it, and "
      "nothing is checked there unless that stage says so. "
      "slop/problem/phase.h says more.");
  BindStageTerms(phase);

  BindSettings<Grid>(
      m, "Grid",
      [](auto& s, auto&& v) {
        auto& [intervals, duration, spacing, scheme, steps, points] = s;
        v("intervals", intervals);
        v("duration", duration);
        v("spacing", spacing);
        v("scheme", scheme);
        v("steps", steps);
        v("points", points);
      },
      "How a Phase is cut into stages. See slop/problem/phase.h.");

  phase
      .def(
          "SetRate",
          [](Phase& self, const Term& rate) {
            self.SetRate(rate.ForStage("rate"));
          },
          "rate"_a, "x' = rate(x, u)")
      .def(
          "SetAcceleration",
          [](Phase& self, const Term& acceleration) {
            self.SetAcceleration(acceleration.ForStage("acceleration"));
          },
          "acceleration"_a, "q'' = acceleration(x, u), with x = [q, v]")
      .def("AddStages", &Phase::AddStages, "grid"_a, "problem"_a);

  nb::class_<OcpProblem>(m, "OcpProblem",
                         "Stages in order, and the initial "
                         "state.")
      .def(
          "__init__",
          [](OcpProblem* self, const Vector& initial_state) {
            new (self) OcpProblem(initial_state.value);
          },
          "initial_state"_a,
          "The first state is fixed to initial_state by default.")
      .def(
          "AddStages",
          [](OcpProblem& self, const Stage& stage, Index count) {
            self.AddStages(stage, count);
          },
          "stage"_a, "count"_a, "Appends `count` copies.")
      .def(
          "AddStage",
          [](OcpProblem& self, const Stage& stage) {
            self.AddStages(stage, 1);
          },
          "stage"_a, "Appends a copy.")
      .def(
          "FreeInitialState",
          [](OcpProblem& self,
             const std::optional<std::vector<Index>>& step_coordinates) {
            if (step_coordinates.has_value()) {
              self.FreeInitialState(*step_coordinates);
            } else {
              self.FreeInitialState();
            }
          },
          "step_coordinates"_a = nb::none(),
          "Free the listed tangent coordinates, or all if omitted, before "
          "creating the solver. The initial point still seeds MakeTrajectory.")
      .def("SetParameterBounds", &OcpProblem::SetParameterBounds, "bounds"_a)
      .def("Validate", [](const OcpProblem& self) { Check(self.Validate()); })
      .def("num_stages", &OcpProblem::num_stages)
      .def("num_parameters", &OcpProblem::num_parameters)
      .def("initial_state",
           [](const OcpProblem& self) {
             return Eigen::VectorXd(self.initial_state());
           })
      .def(
          "MakeTrajectory",
          [](const OcpProblem& self) {
            Check(self.Validate());
            return SharedTrajectory(self.MakeTrajectory());
          },
          "A guess to fill in: states hold the initial state, all else is "
          "zero.");
  m.def(
      "AsNlp", [](const OcpProblem& problem) { return AsNlp(problem.Clone()); },
      "problem"_a,
      "Presents a control problem as an Nlp, for comparison with other "
      "solvers. slop does not need it.");
}

// ---- Trajectories ----

using View = nb::ndarray<nb::numpy, double, nb::ndim<1>>;

// A part of one of the trajectory's vectors.
View MakeView(const SharedTrajectory& of, const double* data, Index size) {
  auto* owner = new std::shared_ptr<Trajectory>(of.owner());
  const nb::capsule keep(owner, [](void* p) noexcept {
    delete static_cast<std::shared_ptr<Trajectory>*>(p);
  });
  return View(const_cast<double*>(data), {static_cast<size_t>(size)}, keep);
}

void CheckStage(const SharedTrajectory& t, Index k) {
  const Index count = t.get().num_stages();
  if (k >= 0 && k < count) return;
  throw nb::index_error(
      absl::StrCat("there is no stage ", k, ", only ", count, " stages")
          .c_str());
}

template <typename Part>
auto StagePart(Part part) {
  return [part](const SharedTrajectory& t, Index k) {
    CheckStage(t, k);
    const ConstVectorRef values = (t.get().*part)(k);
    return MakeView(t, values.data(), values.size());
  };
}

template <typename Part>
auto MultiplierPart(Eigen::VectorXd Trajectory::* from, Part part) {
  return [from, part](const SharedTrajectory& t, Index k) {
    CheckStage(t, k);
    if ((t.get().*from).size() == 0) {
      throw nb::value_error("this trajectory has no multipliers");
    }
    const ConstVectorRef values = (t.get().*part)(k);
    return MakeView(t, values.data(), values.size());
  };
}

// A vector as a property. Assigning replaces it, so earlier views keep the old
// numbers.
void BindVector(nb::class_<SharedTrajectory>& c, const char* name,
                Eigen::VectorXd Trajectory::* vector, const char* doc) {
  c.def_prop_rw(
      name,
      [vector](const SharedTrajectory& t) {
        const Eigen::VectorXd& values = t.get().*vector;
        return MakeView(t, values.data(), values.size());
      },
      [vector, name](SharedTrajectory& t, const Vector& value) {
        // Access by stage relies on the sizes.
        const Index size = (t.get().*vector).size();
        const bool forgets =
            value.value.size() == 0 && vector != &Trajectory::x;
        if (t.get().num_stages() > 0 && value.value.size() != size &&
            !forgets) {
          throw nb::value_error(
              absl::StrCat(name, " has ", size, " entries, not ",
                           value.value.size(),
                           size == 0 ? ". Start from a solution, which has "
                                       "multipliers"
                                     : "")
                  .c_str());
        }
        t.Replace().*vector = value.value;
      },
      nb::for_getter(nb::rv_policy::automatic), doc);
}

void BindTrajectory(nb::module_& m) {
  nb::class_<SharedTrajectory> c(
      m, "Trajectory",
      "A guess or a solution: variables, multipliers and what a warm start "
      "needs. For a control problem, get one from MakeTrajectory.\n\n"
      "Every array is a view: writing to it changes the trajectory, as in\n\n"
      "    guess.state(3)[:] = [0.1, 0.0]\n\n"
      "A view stays valid for as long as you keep it, also without the "
      "trajectory. ShiftHorizon and assigning a whole vector give the "
      "trajectory new memory, and earlier views keep the old numbers. Use "
      ".copy() for an array of your own.");
  c.def(
       "__init__",
       [](SharedTrajectory* self, const Vector& guess) {
         new (self) SharedTrajectory(Trajectory(guess.value));
       },
       "guess"_a, "For an Nlp.")
      .def("num_stages",
           [](const SharedTrajectory& t) { return t.get().num_stages(); })
      .def("state",
           StagePart(static_cast<ConstVectorRef (Trajectory::*)(Index) const>(
               &Trajectory::state)),
           "k"_a, "The state of stage k, as a view.")
      .def("control",
           StagePart(static_cast<ConstVectorRef (Trajectory::*)(Index) const>(
               &Trajectory::control)),
           "k"_a, "The controls of stage k, as a view.")
      .def(
          "parameters",
          [](const SharedTrajectory& t) {
            const ConstVectorRef values = t.get().parameters();
            return MakeView(t, values.data(), values.size());
          },
          "The parameters, as a view.")
      .def("initial_multipliers",
           [](const SharedTrajectory& t) {
             CheckStage(t, 0);
             if (t.get().lambda.size() == 0) {
               throw nb::value_error("this trajectory has no multipliers");
             }
             const ConstVectorRef values = t.get().initial_multipliers();
             return MakeView(t, values.data(), values.size());
           })
      .def("dynamics_multipliers",
           MultiplierPart(&Trajectory::lambda,
                          &Trajectory::dynamics_multipliers),
           "k"_a)
      .def("constraint_multipliers",
           MultiplierPart(&Trajectory::lambda,
                          &Trajectory::constraint_multipliers),
           "k"_a)
      .def("state_bound_multipliers",
           MultiplierPart(&Trajectory::z, &Trajectory::state_bound_multipliers),
           "k"_a)
      .def("control_bound_multipliers",
           MultiplierPart(&Trajectory::z,
                          &Trajectory::control_bound_multipliers),
           "k"_a);
  BindVector(c, "x", &Trajectory::x, "All variables.");
  BindVector(c, "lambda_", &Trajectory::lambda,
             "Multipliers, one per row. Positive when an upper bound is "
             "active. Empty means unknown.");
  BindVector(c, "z", &Trajectory::z,
             "Multipliers of bounds on variables, one per step coordinate.");
  BindVector(c, "penalties", &Trajectory::penalties,
             "One per group of rows, for warm starts.");
  c.def_prop_rw(
       "barrier", [](const SharedTrajectory& t) { return t.get().barrier; },
       [](SharedTrajectory& t, double value) { t.entries().barrier = value; })
      .def(
          "ShiftHorizon",
          [](SharedTrajectory& t) { t.Replace().ShiftHorizon(); },
          "Moves every stage one step earlier, for the same problem one step "
          "later. The last running stage is repeated and the final stage stays "
          "in place.")
      .def(
          "CopyTo",
          [](const SharedTrajectory& t, SharedTrajectory& to) {
            if (t.get().num_stages() == 0 || to.get().num_stages() == 0) {
              throw nb::value_error("both trajectories need stages");
            }
            t.get().CopyTo(&to.Replace());
          },
          "to"_a,
          "Copies everything that has the same size in `to`, stage by stage.")
      .def("__copy__",
           [](const SharedTrajectory& t) { return SharedTrajectory(t.get()); })
      .def("__deepcopy__", [](const SharedTrajectory& t, nb::handle) {
        return SharedTrajectory(t.get());
      });
}

void BindCheckDerivatives(nb::module_& m) {
  nb::class_<DerivativeError>(
      m, "DerivativeError",
      "A derivative that disagrees with finite differences.")
      .def_ro("function", &DerivativeError::function)
      .def_ro("stage", &DerivativeError::stage)
      .def_ro("row", &DerivativeError::row)
      .def_ro("col", &DerivativeError::col)
      .def_ro("variable", &DerivativeError::variable)
      .def_ro("analytic", &DerivativeError::analytic)
      .def_ro("numeric", &DerivativeError::numeric)
      .def("__repr__",
           [](const DerivativeError& error) { return ToString(error); });
  const char* doc =
      "Compares every derivative that you supply with finite differences at "
      "one "
      "point, and lists those that disagree. For small problems.";
  m.def(
      "CheckDerivatives",
      [](Nlp& problem, const Vector& x, double tolerance) {
        return Check(CheckDerivatives(problem, x.value, tolerance));
      },
      "problem"_a, "x"_a, "tolerance"_a = 1e-5, doc);
  m.def(
      "CheckDerivatives",
      [](OcpProblem& problem, const SharedTrajectory& at, double tolerance) {
        return Check(CheckDerivatives(problem, at.get(), tolerance));
      },
      "problem"_a, "at"_a, "tolerance"_a = 1e-5, doc);
}

}  // namespace

void BindProblems(nb::module_& m) {
  BindBounds(m);
  BindManifolds(m);
  BindNlps(m);
  BindTrajectory(m);
  BindControlProblems(m);
  BindCheckDerivatives(m);
}

}  // namespace slop::python
