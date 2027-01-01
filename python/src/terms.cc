// Functions from Python as terms. They run with Python's lock, which the solver
// holds for a whole solve, and on its thread only.

#include "python/src/terms.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "slop/problem/integrate.h"

namespace slop::python {

using Inputs = absl::Span<const ConstVectorRef>;

// A function of several vectors. Derivatives are by all their entries, in
// order, and are written to dense blocks that hold zeros.
class Function {
 public:
  virtual ~Function() = default;
  virtual Index size() const = 0;
  virtual bool has_jacobian() const = 0;
  virtual bool has_hessian() const = 0;
  virtual std::string name() const = 0;
  // How many of `available` inputs it takes, or -1 if it needs more.
  virtual Index NumInputs(Index available) const = 0;
  // Empty if inputs of these sizes fit.
  virtual std::string CheckSizes(absl::Span<const Index> /*sizes*/) const {
    return "";
  }
  virtual void Evaluate(Inputs inputs, VectorRef values,
                        MatrixRef* jacobian) const = 0;
  virtual void AddHessian(Inputs inputs, const ConstVectorRef& weights,
                          MatrixRef hessian) const = 0;
};

namespace {

// ---- CasADi ----

// Compiled functions of all inputs in one vector z, with the arrays that they
// read and write. python/slop/_functions.py makes them.
class CasadiFunction final : public Function {
 public:
  using Array = nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
  using IndexArray =
      nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

  // One function, the array it writes, and the entry of each number there.
  struct Compiled {
    nb::object call;
    Array out;
    IndexArray rows;
    IndexArray cols;

    explicit Compiled(const nb::tuple& parts)
        : call(parts[0]),
          out(nb::cast<Array>(parts[1])),
          rows(nb::cast<IndexArray>(parts[2])),
          cols(nb::cast<IndexArray>(parts[3])) {}

    void Call() const {
      // If CasADi fails, it writes nothing. NaN means "undefined here".
      std::fill_n(out.data(), out.size(),
                  std::numeric_limits<double>::quiet_NaN());
      call();
    }
  };

  CasadiFunction(std::string name, std::vector<Index> sizes, Array z,
                 Array weights, nb::tuple values, nb::tuple jacobian,
                 nb::callable make_hessian)
      : name_(std::move(name)),
        sizes_(std::move(sizes)),
        z_(std::move(z)),
        weights_(std::move(weights)),
        values_(values),
        jacobian_(jacobian),
        make_hessian_(std::move(make_hessian)) {}

  Index size() const override { return static_cast<Index>(weights_.size()); }
  bool has_jacobian() const override { return true; }
  bool has_hessian() const override { return true; }
  std::string name() const override { return name_; }
  Index NumInputs(Index available) const override {
    const Index count = static_cast<Index>(sizes_.size());
    return count <= available ? count : -1;
  }
  std::string CheckSizes(absl::Span<const Index> sizes) const override {
    for (size_t i = 0; i < sizes_.size(); ++i) {
      if (sizes[i] != sizes_[i]) {
        return absl::StrCat("input ", i, " of ", name_, " has ", sizes_[i],
                            " entries, but gets ", sizes[i]);
      }
    }
    return "";
  }

  void Evaluate(Inputs inputs, VectorRef values,
                MatrixRef* jacobian) const override {
    Load(inputs);
    values_.Call();
    values = Eigen::Map<const Eigen::VectorXd>(values_.out.data(), size());
    if (jacobian == nullptr) return;
    jacobian_.Call();
    Add(jacobian_, *jacobian);
  }

  void AddHessian(Inputs inputs, const ConstVectorRef& weights,
                  MatrixRef hessian) const override {
    // Made late, since many methods never ask.
    if (hessian_ == nullptr) {
      hessian_ =
          std::make_unique<Compiled>(nb::cast<nb::tuple>(make_hessian_()));
    }
    Load(inputs);
    std::copy_n(weights.data(), weights.size(), weights_.data());
    hessian_->Call();
    Add(*hessian_, hessian);
  }

 private:
  void Load(Inputs inputs) const {
    double* next = z_.data();
    for (const ConstVectorRef& input : inputs) {
      next = std::copy_n(input.data(), input.size(), next);
    }
  }
  static void Add(const Compiled& from, const MatrixRef& to) {
    auto matrix = to.dense();
    for (size_t i = 0; i < from.out.size(); ++i) {
      matrix(from.rows.data()[i], from.cols.data()[i]) += from.out.data()[i];
    }
  }

  std::string name_;
  std::vector<Index> sizes_;
  Array z_;
  Array weights_;
  Compiled values_;
  Compiled jacobian_;
  nb::callable make_hessian_;
  mutable std::unique_ptr<Compiled> hessian_;
};

// ---- Plain Python ----

[[noreturn]] void Raise(PyObject* type, const std::string& message) {
  PyErr_SetString(type, message.c_str());
  throw nb::python_error();
}

class PlainFunction final : public Function {
 public:
  PlainFunction(Index size, Index num_inputs, nb::callable function,
                std::optional<nb::callable> jacobian,
                std::optional<nb::callable> hessian)
      : size_(size),
        num_inputs_(num_inputs),
        function_(std::move(function)),
        jacobian_(std::move(jacobian)),
        hessian_(std::move(hessian)) {}

  Index size() const override { return size_; }
  bool has_jacobian() const override { return jacobian_.has_value(); }
  bool has_hessian() const override { return hessian_.has_value(); }
  std::string name() const override {
    return nb::hasattr(function_, "__name__")
               ? nb::cast<std::string>(function_.attr("__name__"))
               : nb::repr(function_).c_str();
  }
  Index NumInputs(Index available) const override {
    if (num_inputs_ < 0) return available;  // *args
    return num_inputs_ <= available ? num_inputs_ : -1;
  }

  void Evaluate(Inputs inputs, VectorRef values,
                MatrixRef* jacobian) const override {
    const nb::tuple arguments = Arguments(inputs, nullptr);
    values = Call("The function", function_, arguments, size_, 1);
    if (jacobian != nullptr) {
      jacobian->dense() =
          Call("The Jacobian", *jacobian_, arguments, size_, jacobian->cols());
    }
  }

  void AddHessian(Inputs inputs, const ConstVectorRef& weights,
                  MatrixRef hessian) const override {
    const Index n = hessian.cols();
    hessian.dense().triangularView<Eigen::Lower>() +=
        Call("The Hessian", *hessian_, Arguments(inputs, &weights), n, n);
  }

 private:
  // Copies, so that it does no harm to keep or to change them.
  static nb::tuple Arguments(Inputs inputs, const ConstVectorRef* weights) {
    nb::list arguments;
    for (const ConstVectorRef& input : inputs) {
      arguments.append(nb::cast(Eigen::VectorXd(input)));
    }
    if (weights != nullptr) {
      arguments.append(nb::cast(Eigen::VectorXd(*weights)));
    }
    return nb::tuple(arguments);
  }

  static Eigen::MatrixXd Call(const char* what, const nb::callable& function,
                              const nb::tuple& arguments, Index rows,
                              Index cols) {
    const nb::object result = function(*arguments);
    if (result.is_none()) {  // Which numpy would take for NaN.
      Raise(PyExc_TypeError, absl::StrCat(what, " returned None"));
    }
    const auto array = AsArray(result);
    // A single row or column can be a plain vector, or a number.
    const bool fits = array.ndim() == 2
                          ? array.shape(0) == rows && array.shape(1) == cols
                          : array.ndim() < 2 && (rows == 1 || cols == 1) &&
                                static_cast<Index>(array.size()) == rows * cols;
    if (!fits) {
      std::string shape;
      for (size_t i = 0; i < array.ndim(); ++i) {
        absl::StrAppend(&shape, i > 0 ? ", " : "", array.shape(i));
      }
      Raise(PyExc_ValueError,
            absl::StrCat(what, " returned an array of shape (", shape,
                         "), but needs (", rows, ", ", cols, ")"));
    }
    return Eigen::Map<const Eigen::MatrixXd>(array.data(), rows, cols);
  }

  Index size_;
  Index num_inputs_;  // -1: any number.
  nb::callable function_;
  std::optional<nb::callable> jacobian_;
  std::optional<nb::callable> hessian_;
};

// ---- As terms ----

// Runs `body`, and adds to an exception where it comes from.
template <typename Body>
void WithNote(const std::string& term, const Function& function, Index stage,
              const Body& body) {
  const auto note = [&] {
    std::string text =
        absl::StrCat("in the term \"", term, "\", function ", function.name());
    if (stage >= 0) absl::StrAppend(&text, ", stage ", stage);
    return text;
  };
  try {
    body();
  } catch (nb::python_error& error) {
    error.value().attr("add_note")(note());
    throw;
  }
}

class PythonStageTerm final : public StageTerm {
 public:
  PythonStageTerm(std::string name, std::shared_ptr<const Function> function)
      : name_(std::move(name)), function_(std::move(function)) {}

  Index size() const override { return function_->size(); }
  bool has_jacobian() const override { return function_->has_jacobian(); }
  bool has_hessian() const override { return function_->has_hessian(); }
  bool uses_coordinates() const override { return true; }
  absl::Status Validate(const StageStructure& stage) const override {
    const Index count = function_->NumInputs(3);
    if (count < 0) {
      return absl::InvalidArgumentError(
          absl::StrCat(function_->name(),
                       " takes more inputs than the state, the controls and "
                       "the parameters of a stage"));
    }
    const Index sizes[] = {stage.state->point_size(), stage.num_controls,
                           stage.num_parameters};
    const std::string problem =
        function_->CheckSizes(absl::MakeSpan(sizes, count));
    return problem.empty() ? absl::OkStatus()
                           : absl::InvalidArgumentError(problem);
  }

  void Evaluate(const StagePoint& at, const SharedValues&, VectorRef values,
                MatrixRef* jacobian) const override {
    const ConstVectorRef all[] = {at.x, at.u, at.parameters};
    const Inputs inputs = Take(all);
    WithNote(name_, *function_, at.index, [&] {
      if (jacobian == nullptr) {
        function_->Evaluate(inputs, values, nullptr);
        return;
      }
      jacobian->dense().setZero();
      MatrixRef block = jacobian->Block(0, 0, size(), NumEntries(inputs));
      function_->Evaluate(inputs, values, &block);
    });
  }
  void AddHessian(const StagePoint& at, const SharedValues&,
                  const ConstVectorRef& weights,
                  MatrixRef hessian) const override {
    const ConstVectorRef all[] = {at.x, at.u, at.parameters};
    const Inputs inputs = Take(all);
    const Index n = NumEntries(inputs);
    WithNote(name_, *function_, at.index, [&] {
      function_->AddHessian(inputs, weights, hessian.Block(0, 0, n, n));
    });
  }

 private:
  Inputs Take(Inputs all) const {
    return all.first(function_->NumInputs(static_cast<Index>(all.size())));
  }
  static Index NumEntries(Inputs inputs) {
    Index n = 0;
    for (const ConstVectorRef& input : inputs) n += input.size();
    return n;
  }

  std::string name_;
  std::shared_ptr<const Function> function_;
};

class PythonBlockTerm final : public BlockTerm {
 public:
  PythonBlockTerm(std::string name, std::shared_ptr<const Function> function)
      : name_(std::move(name)), function_(std::move(function)) {}

  Index size() const override { return function_->size(); }
  bool has_jacobian() const override { return function_->has_jacobian(); }
  bool has_hessian() const override { return function_->has_hessian(); }
  bool uses_coordinates() const override { return true; }
  bool Accepts(Index num_blocks) const override {
    return function_->NumInputs(num_blocks) == num_blocks;
  }
  bool AcceptsSizes(absl::Span<const Index> sizes) const override {
    return function_->CheckSizes(sizes).empty();
  }

  void Evaluate(Inputs blocks, VectorRef values,
                MatrixRef* jacobian) const override {
    WithNote(name_, *function_, -1, [&] {
      if (jacobian != nullptr) jacobian->dense().setZero();
      function_->Evaluate(blocks, values, jacobian);
    });
  }
  void AddHessian(Inputs blocks, const ConstVectorRef& weights,
                  MatrixRef hessian) const override {
    WithNote(name_, *function_, -1,
             [&] { function_->AddHessian(blocks, weights, hessian); });
  }

 private:
  std::string name_;
  std::shared_ptr<const Function> function_;
};

}  // namespace

std::shared_ptr<const StageTerm> Term::ForStage(const std::string& name) const {
  if (stage_ != nullptr) return stage_;
  return std::make_shared<PythonStageTerm>(name, function_);
}

std::shared_ptr<const BlockTerm> Term::ForBlocks(
    const std::string& name) const {
  if (function_ == nullptr) {
    throw nb::type_error("Integrate and RunningCost make terms of a stage");
  }
  return std::make_shared<PythonBlockTerm>(name, function_);
}

void BindTerms(nb::module_& m) {
  nb::class_<Term>(m, "Term",
                   "A function with its derivatives, to add to a builder or a "
                   "Phase. Made by Casadi, Function and Integrate.");

  // For _functions.py.
  m.def("_casadi_term", [](std::string name, std::vector<Index> sizes,
                           CasadiFunction::Array z,
                           CasadiFunction::Array weights, nb::tuple values,
                           nb::tuple jacobian, nb::callable make_hessian) {
    return Term(std::make_shared<const CasadiFunction>(
        std::move(name), std::move(sizes), std::move(z), std::move(weights),
        std::move(values), std::move(jacobian), std::move(make_hessian)));
  });
  m.def(
      "_plain_term",
      [](Index size, Index num_inputs, nb::callable function,
         std::optional<nb::callable> jacobian,
         std::optional<nb::callable> hessian) {
        return Term(std::make_shared<const PlainFunction>(
            size, num_inputs, std::move(function), std::move(jacobian),
            std::move(hessian)));
      },
      "size"_a, "num_inputs"_a, "function"_a, "jacobian"_a.none(),
      "hessian"_a.none());

  nb::enum_<Scheme>(m, "Scheme", "See slop/problem/integrate.h.")
      .value("Euler", Scheme::kEuler)
      .value("SemiImplicitEuler", Scheme::kSemiImplicitEuler)
      .value("Heun", Scheme::kHeun)
      .value("Rk4", Scheme::kRk4)
      .value("Radau5", Scheme::kRadau5);

  nb::class_<StepLength>(
      m, "StepLength",
      "How long an interval lasts: a number, or a multiple of a variable. A "
      "plain number works wherever one is expected.")
      .def(nb::init_implicit<double>(), "value"_a)
      .def_static("Parameter", &StepLength::Parameter, "index"_a,
                  "factor"_a = 1.0)
      .def_static("Control", &StepLength::Control, "index"_a, "factor"_a = 1.0)
      .def("__repr__", [](const StepLength& h) {
        return h.is_variable()
                   ? absl::StrCat("StepLength(", h.factor(), " * variable)")
                   : absl::StrCat("StepLength(", h.factor(), ")");
      });

  m.def(
      "Integrate",
      [](const Term& rate, StepLength h, Scheme scheme, int steps) {
        return Term(Integrate(rate.ForStage("rate"), h, scheme, steps));
      },
      "rate"_a, "h"_a, "scheme"_a = Scheme::kRk4, "steps"_a = 1,
      "The state after an interval of length h in which x' = rate(x, u) and u "
      "is constant.");
  m.def(
      "IntegrateAcceleration",
      [](const Term& acceleration, StepLength h, Scheme scheme, int steps) {
        return Term(IntegrateAcceleration(acceleration.ForStage("acceleration"),
                                          h, scheme, steps));
      },
      "acceleration"_a, "h"_a, "scheme"_a = Scheme::kSemiImplicitEuler,
      "steps"_a = 1,
      "The same for q'' = acceleration(x, u), with the state x = [q, v].");
  m.def(
      "RunningCost",
      [](const Term& cost, StepLength h) {
        return Term(RunningCost(cost.ForStage("running cost"), h));
      },
      "cost"_a, "h"_a,
      "h times a cost per unit of time. For residuals, h belongs in the "
      "weight.");
}

}  // namespace slop::python
