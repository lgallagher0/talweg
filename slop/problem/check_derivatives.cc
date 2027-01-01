#include "slop/problem/check_derivatives.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "slop/core/stored_matrix.h"
#include "slop/problem/evaluator.h"
#include "slop/problem/finite_difference.h"
#include "slop/problem/nlp_view.h"
#include "slop/problem/stage_evaluator.h"

namespace slop {
namespace {

constexpr DerivativeSource kDifference = DerivativeSource::kFiniteDifference;
constexpr double kRoughTolerance = 1e-3;
// Moves away from the point and back, to find entries that are not rewritten.
constexpr double kDetour = 1e-2;

// Relative error of a function that adds up many terms.
constexpr double kRoundoff = 1e-13;

// Rows that are reported under one name.
struct NamedRows {
  std::string name;
  Index size = 0;
  bool analytic = true;
};

class Report {
 public:
  Report(double tolerance, Index stage, std::vector<std::string> variables)
      : tolerance_(tolerance),
        stage_(stage),
        variables_(std::move(variables)) {}

  void CompareRows(const std::vector<NamedRows>& groups,
                   const Eigen::MatrixXd& analytic,
                   const Eigen::MatrixXd& numeric) {
    Index first = 0;
    for (const NamedRows& group : groups) {
      for (Index i = 0; i < group.size && group.analytic; ++i) {
        for (Index j = 0; j < analytic.cols(); ++j) {
          Compare(group.name, i, j, analytic(first + i, j),
                  numeric(first + i, j), tolerance_);
        }
      }
      first += group.size;
    }
  }

  // Returns whether they agree.
  bool CompareHessians(const std::string& name, const Eigen::MatrixXd& analytic,
                       const Eigen::MatrixXd& numeric, bool rough) {
    const size_t before = errors_.size();
    for (Index j = 0; j < analytic.cols(); ++j) {
      for (Index i = j; i < analytic.rows(); ++i) {
        Compare(absl::StrCat(name, " Hessian"), i, j, analytic(i, j),
                numeric(i, j),
                rough ? std::max(tolerance_, kRoughTolerance) : tolerance_);
      }
    }
    return errors_.size() == before;
  }

  // Checks the loss of a group whose residuals have this squared norm. Those of
  // the library have their own tests.
  void CheckLoss(const ResidualGroup& group, double squared_norm) {
    const auto* custom = std::get_if<CustomLoss>(&group.loss);
    if (custom == nullptr || squared_norm == 0.0) return;
    const LossFunction& loss = *custom->function;
    const LossValue at = loss.Evaluate(squared_norm);
    const double size = std::max(1.0, std::abs(at.first));
    const std::string name = absl::StrCat("loss of residual ", group.name);

    const double step = kCentralStep * squared_norm;
    // Losses compute small values from numbers as large as the squared norm at
    // which their slope changes, and leave the roundoff of those.
    const double scale =
        at.second == 0.0 ? 0.0 : std::abs(at.first / at.second);
    const double roundoff =
        kRoundoff * (std::abs(at.value) + size * scale) / step;
    CompareNumbers(name, 0, 0, "|r|^2", at.first,
                   (loss.Evaluate(squared_norm + step).value -
                    loss.Evaluate(squared_norm - step).value) /
                       (2.0 * step),
                   tolerance_ + roundoff, 1.0);

    // Where two pieces of a loss meet, the slope has a kink. Either side will
    // do.
    const auto slope = [&](double h) {
      return (loss.Evaluate(squared_norm + h).first - at.first) / h;
    };
    const double after = slope(kOneSidedStep * squared_norm);
    const double before = slope(-kOneSidedStep * squared_norm);
    const bool is_after =
        std::abs(after - at.second) <= std::abs(before - at.second);
    CompareNumbers(absl::StrCat("slope of the ", name), 0, 0, "|r|^2",
                   at.second, is_after ? after : before, tolerance_,
                   size / squared_norm);
  }

  void Drop(size_t size) { errors_.resize(size); }
  size_t size() const { return errors_.size(); }
  std::vector<DerivativeError>& errors() { return errors_; }

 private:
  void Compare(const std::string& name, Index row, Index col, double analytic,
               double numeric, double tolerance) {
    CompareNumbers(name, row, col, variables_[col], analytic, numeric,
                   tolerance, 1.0);
  }
  // `unit` is the size below which errors are absolute.
  void CompareNumbers(const std::string& name, Index row, Index col,
                      const std::string& variable, double analytic,
                      double numeric, double tolerance, double unit) {
    const double size = std::max({unit, std::abs(analytic), std::abs(numeric)});
    // What is undefined agrees with nothing.
    if (std::isfinite(analytic) && std::isfinite(numeric) &&
        std::abs(analytic - numeric) <= tolerance * size) {
      return;
    }
    // The same entry can be wrong on both visits to the point.
    for (const DerivativeError& e : errors_) {
      if (e.row == row && e.col == col && e.function == name) return;
    }
    errors_.push_back({name, stage_, row, col, variable, analytic, numeric});
  }

  double tolerance_;
  Index stage_;
  std::vector<std::string> variables_;
  std::vector<DerivativeError> errors_;
};

// Moves every coordinate a little, inside bounds.
Eigen::VectorXd Detour(const ProbeSpace& space, const Eigen::VectorXd& z) {
  ProbeSteps steps{Eigen::VectorXd::Zero(space.num_steps()),
                   Eigen::VectorXd::Zero(space.num_steps())};
  space.ChooseSteps(z, 0.0, kDetour, &steps);
  std::vector<Index> all(space.num_steps());
  for (size_t j = 0; j < all.size(); ++j) all[j] = static_cast<Index>(j);
  Eigen::VectorXd dx = Eigen::VectorXd::Zero(space.num_steps());
  Eigen::VectorXd result = z;
  space.Move(z, all, 1.0, steps.plus - steps.minus, dx, result);
  return result;
}

// The derivatives of f(z), a vector, by each step coordinate. `used` gets the
// steps.
template <typename F>
Eigen::MatrixXd Differences(ProbeSpace& space, const Eigen::VectorXd& z,
                            double central, double one_sided, const F& f,
                            ProbeSteps* used = nullptr) {
  const Index n = space.num_steps();
  ProbeSteps steps{Eigen::VectorXd::Zero(n), Eigen::VectorXd::Zero(n)};
  space.ChooseSteps(z, central, one_sided, &steps);
  Eigen::MatrixXd result(f(z).size(), n);
  Eigen::VectorXd dx = Eigen::VectorXd::Zero(n);
  Eigen::VectorXd point = z;
  const auto difference = [&](Index j) {
    const absl::Span<const Index> column(&j, 1);
    space.Move(z, column, 1.0, steps.plus, dx, point);
    const Eigen::VectorXd plus = f(point);
    space.Move(z, column, -1.0, steps.minus, dx, point);
    const double step = steps.plus[j] + steps.minus[j];
    result.col(j) = (plus - f(point)) / step;
    space.Restore(z, column, point);
    return result.col(j).allFinite();
  };
  for (Index j = 0; j < n; ++j) {
    if (difference(j)) continue;
    space.TryEachSide(z, j, one_sided, &steps, [&] { return difference(j); });
  }
  if (used != nullptr) *used = std::move(steps);
  return result;
}

// ---- General problems ----

ProbeSpace MakeSpace(const NlpStructure& s, const ProblemInfo& info) {
  ProbeSpace space = s.manifold == nullptr
                         ? ProbeSpace(nullptr, info.num_points)
                         : ProbeSpace(s.manifold, 0);
  space.lower = info.lower;
  space.upper = info.upper;
  return space;
}

// What the problem's own code writes.
struct NlpMatrices {
  Eigen::VectorXd gradient;
  StoredMatrix residual_jacobian;
  StoredMatrix jacobian;
};

class NlpChecker {
 public:
  explicit NlpChecker(Nlp& problem) : problem_(problem) {}

  // Checks the structure.
  absl::Status Setup() {
    // Residuals are left out of the evaluator's results, not of its checks.
    NlpStructure s = problem_.structure();
    for (ResidualGroup& group : s.residuals) {
      group.loss = LeastSquares{.weight = 0.0};
    }
    if (!s.hessian.has_value()) {
      s.hessian = kDifference;
      for (ConstraintGroup& group : s.constraints) group.hessian.reset();
      s.objective_hessian.reset();
    }
    auto evaluator = MakeEvaluator(std::make_unique<NlpView>(&problem_, s), {});
    if (!evaluator.ok()) return evaluator.status();
    evaluator_ = *std::move(evaluator);
    evaluator_->StartSolve();
    space_ = MakeSpace(s, info());
    for (const ResidualGroup& group : structure().residuals) {
      num_residuals_ += group.size;
    }
    return absl::OkStatus();
  }

  const NlpStructure& structure() const { return problem_.structure(); }
  const ProblemInfo& info() const { return evaluator_->info(); }
  Evaluator& evaluator() { return *evaluator_; }
  ProbeSpace& space() { return space_; }

  absl::Status CheckPoint(const ConstVectorRef& x) const {
    if (x.size() != info().num_points) {
      return absl::InvalidArgumentError(
          absl::StrCat("The point has size ", x.size(), ", but there are ",
                       info().num_points, " variables"));
    }
    return absl::OkStatus();
  }

  NlpMatrices MakeMatrices() const {
    const Index n = info().num_steps;
    const Index m = info().num_rows;
    NlpMatrices matrices;
    matrices.gradient = Eigen::VectorXd::Zero(n);
    if (const auto* sparse = std::get_if<SparseLayout>(&structure().layout)) {
      matrices.jacobian = StoredMatrix::Sparse(m, n, sparse->jacobian);
      matrices.residual_jacobian =
          StoredMatrix::Sparse(num_residuals_, n, sparse->residual_jacobian);
    } else if (info().ocp != nullptr) {
      matrices.jacobian = StoredMatrix::OcpJacobian(info().ocp);
      matrices.residual_jacobian =
          StoredMatrix::OcpResidualJacobian(info().ocp);
    } else {
      matrices.jacobian = StoredMatrix::Dense(m, n);
      matrices.residual_jacobian = StoredMatrix::Dense(num_residuals_, n);
    }
    return matrices;
  }

  // Calls the user's code for whatever it writes itself.
  void CallAnalytic(const Eigen::VectorXd& x, NlpMatrices* matrices) {
    problem_.NewPoint(x);
    matrices->gradient.setZero();
    VectorRef gradient = matrices->gradient;
    problem_.Objective(
        x, structure().gradient == kDifference ? nullptr : &gradient);
    Eigen::VectorXd values = Eigen::VectorXd::Zero(num_residuals_);
    const auto any_analytic = [](const std::vector<NamedRows>& groups) {
      return std::any_of(groups.begin(), groups.end(),
                         [](const NamedRows& g) { return g.analytic; });
    };
    if (any_analytic(Residuals())) {
      MatrixRef ref = matrices->residual_jacobian.ref();
      problem_.Residuals(x, values, &ref);
    }
    if (any_analytic(Constraints())) {
      values = Eigen::VectorXd::Zero(info().num_rows);
      MatrixRef ref = matrices->jacobian.ref();
      problem_.Constraints(x, values, &ref);
    }
  }

  // What the problem writes. Only if it supplies a part of it.
  Eigen::MatrixXd ResidualHessian(const Eigen::VectorXd& x,
                                  const Eigen::VectorXd& weights) {
    const Index n = info().num_steps;
    StoredMatrix matrix;
    if (const auto* sparse = std::get_if<SparseLayout>(&structure().layout)) {
      matrix = StoredMatrix::Sparse(n, n, sparse->residual_hessian, true);
    } else if (info().ocp != nullptr) {
      matrix = StoredMatrix::OcpHessian(info().ocp);
    } else {
      matrix = StoredMatrix::Dense(n, n, true);
    }
    problem_.NewPoint(x);
    problem_.ResidualHessian(x, weights, matrix.ref());
    return matrix.ToDense();
  }

  // The objective, residuals and constraints.
  Eigen::VectorXd Values(const Eigen::VectorXd& x) {
    Eigen::VectorXd values =
        Eigen::VectorXd::Zero(1 + num_residuals_ + info().num_rows);
    problem_.NewPoint(x);
    values[0] = problem_.Objective(x, nullptr);
    if (num_residuals_ > 0) {
      problem_.Residuals(x, values.segment(1, num_residuals_), nullptr);
    }
    if (info().num_rows > 0) {
      problem_.Constraints(x, values.tail(info().num_rows), nullptr);
    }
    return values;
  }
  // Their derivatives, one row each.
  Eigen::MatrixXd Numeric(const Eigen::VectorXd& x) {
    return Differences(space_, x, kCentralStep, kOneSidedStep,
                       [&](const Eigen::VectorXd& z) { return Values(z); });
  }
  Eigen::MatrixXd Analytic(const Eigen::VectorXd& x, NlpMatrices* matrices) {
    CallAnalytic(x, matrices);
    Eigen::MatrixXd rows(1 + num_residuals_ + info().num_rows,
                         info().num_steps);
    rows << matrices->gradient.transpose(),
        matrices->residual_jacobian.ToDense(), matrices->jacobian.ToDense();
    return rows;
  }

  std::vector<NamedRows> Residuals() const {
    std::vector<NamedRows> groups;
    for (const ResidualGroup& g : structure().residuals) {
      groups.push_back(
          {absl::StrCat("residual ", g.name), g.size,
           g.jacobian.value_or(structure().residual_jacobian) != kDifference});
    }
    return groups;
  }
  std::vector<NamedRows> Constraints() const {
    std::vector<NamedRows> groups;
    for (const ConstraintGroup& g : structure().constraints) {
      groups.push_back(
          {absl::StrCat("constraint ", g.name), g.lower.size(),
           g.jacobian.value_or(structure().jacobian) != kDifference});
    }
    return groups;
  }
  Index num_residuals() const { return num_residuals_; }

 private:
  Nlp& problem_;
  std::unique_ptr<Evaluator> evaluator_;
  ProbeSpace space_;
  Index num_residuals_ = 0;
};

// Rough numbers of about the same size.
Eigen::VectorXd SomeWeights(Index size) {
  Eigen::VectorXd weights(size);
  for (Index i = 0; i < size; ++i) weights[i] = 1.0 + 0.5 * std::sin(1.0 + i);
  return weights;
}

// Compares `analytic` with differences of `gradient`, a function of the point.
template <typename Gradient>
bool CompareWithGradient(NlpChecker& checker, const Eigen::VectorXd& x,
                         const std::string& name,
                         const Eigen::MatrixXd& analytic, bool rough,
                         const Gradient& gradient, Report* report) {
  const Eigen::MatrixXd columns =
      Differences(checker.space(), x, rough ? kNestedStep : kCentralStep,
                  rough ? kNestedStep : kOneSidedStep, gradient);
  const Eigen::MatrixXd numeric = 0.5 * (columns + columns.transpose());
  return report->CompareHessians(name, analytic, numeric, rough);
}

// The same for the sum of the residuals of one group, with weights.
void CheckResidualHessian(NlpChecker& checker, const Eigen::VectorXd& x,
                          const NamedRows& group, Index row, Report* report) {
  Eigen::VectorXd weights = Eigen::VectorXd::Zero(checker.num_residuals());
  weights.segment(row, group.size) = SomeWeights(group.size);
  NlpMatrices matrices = checker.MakeMatrices();
  const auto gradient = [&](const Eigen::VectorXd& z) -> Eigen::VectorXd {
    if (!group.analytic) {
      return checker.Numeric(z).middleRows(1, weights.size()).transpose() *
             weights;
    }
    checker.CallAnalytic(z, &matrices);
    Eigen::VectorXd g = Eigen::VectorXd::Zero(checker.info().num_steps);
    matrices.residual_jacobian.TransposeMultiplyAdd(1.0, weights, g);
    return g;
  };
  CompareWithGradient(checker, x, group.name,
                      checker.ResidualHessian(x, weights), !group.analytic,
                      gradient, report);
}

// Compares the Hessian of objective * f + weights' c. Returns whether it is
// right.
bool CheckNlpHessian(NlpChecker& checker, const Eigen::VectorXd& x,
                     const std::string& name, double objective,
                     const Eigen::VectorXd& weights, bool rough,
                     Report* report) {
  Evaluator& evaluator = checker.evaluator();
  // What is undefined shows up as NaN, which agrees with nothing.
  (void)evaluator.EvaluateDerivatives(x);
  (void)evaluator.EvaluateHessian({.objective = objective}, weights);
  const Eigen::MatrixXd analytic = evaluator.hessian().ToDense();
  const auto gradient = [&](const Eigen::VectorXd& z) {
    (void)evaluator.EvaluateDerivatives(z);
    Eigen::VectorXd g = objective * evaluator.derivatives().gradient;
    evaluator.derivatives().jacobian.TransposeMultiplyAdd(1.0, weights, g);
    return g;
  };
  return CompareWithGradient(checker, x, name, analytic, rough, gradient,
                             report);
}

// ---- Control problems ----

// First derivatives of a stage. The next state is where the stage predicts it,
// so rows of the dynamics are steps at that point, as the stage writes them.
struct StageMatrices {
  StageMatrices(const StageOffsets& s, Index n)
      : residuals(Eigen::MatrixXd::Zero(s.num_residuals, n)),
        dynamics(Eigen::MatrixXd::Zero(s.num_dynamics, n)),
        next(Eigen::MatrixXd::Zero(s.num_dynamics, s.num_dynamics)),
        constraints(Eigen::MatrixXd::Zero(s.num_constraints, n)),
        parts{.cost = true,
              .residuals = s.num_residuals > 0,
              .dynamics = s.num_dynamics > 0,
              .constraints = s.num_constraints > 0} {}

  void Evaluate(StageEvaluator& stage, const ConstVectorRef& xu,
                const ConstVectorRef& p) {
    stage.ForgetPoint();  // Another evaluator may have moved the stage.
    stage.MoveTo(xu, p);
    const Eigen::VectorXd predicted =
        parts.dynamics ? stage.NextState() : Eigen::VectorXd();
    stage.Differentiate(parts, predicted, residuals, dynamics, next,
                        constraints);
  }

  Eigen::MatrixXd residuals;
  Eigen::MatrixXd dynamics;
  Eigen::MatrixXd next;
  Eigen::MatrixXd constraints;
  StageParts parts;
};

void CheckStage(Stage& stage, Index k, const StageOffsets& s,
                const Bounds& parameters, const Eigen::VectorXd& xu,
                const Eigen::VectorXd& p, double tolerance,
                std::vector<DerivativeError>* errors) {
  const StageStructure& structure = stage.structure();
  StageEvaluator own(&stage, k, {});
  StageEvaluator numeric(&stage, k, {.replace_first = true});
  StageEvaluator second(&stage, k, {.replace_second = true});
  for (StageEvaluator* e : {&own, &numeric, &second}) e->Restart(parameters);
  const Index n = own.num_steps();

  std::vector<std::string> variables(n);
  for (Index j = 0; j < n; ++j) {
    const Index control = j - s.nx;
    const Index parameter = control - s.nu;
    const Index i = own.space().point_of_step()[j];
    variables[j] = parameter >= 0 ? absl::StrCat("parameters[", parameter, "]")
                   : control >= 0 ? absl::StrCat("u[", control, "]")
                   : i >= 0       ? absl::StrCat("x[", i, "]")
                                  : absl::StrCat("step ", j, " of x");
  }
  Report report(tolerance, k, variables);

  const std::vector<NamedRows> cost = {{"cost", 1}};
  const std::vector<NamedRows> dynamics = {{"dynamics", s.num_dynamics}};
  std::vector<NamedRows> residuals, constraints;
  for (const ResidualGroup& g : structure.residuals) {
    residuals.push_back({absl::StrCat("residual ", g.name), g.size});
  }
  for (const ConstraintGroup& g : structure.constraints) {
    constraints.push_back(
        {absl::StrCat("constraint ", g.name), g.lower.size()});
  }

  Eigen::VectorXd z(xu.size() + p.size());
  z << xu, p;
  const Eigen::VectorXd other = Detour(own.space(), z);
  StageMatrices expected(s, n);
  expected.Evaluate(numeric, xu, p);
  StageMatrices found(s, n);
  for (bool again : {false, true}) {
    if (again) {
      found.Evaluate(own, other.head(xu.size()), other.tail(p.size()));
    }
    found.Evaluate(own, xu, p);
    report.CompareRows(cost, own.cost_gradient().transpose(),
                       numeric.cost_gradient().transpose());
    report.CompareRows(residuals, found.residuals, expected.residuals);
    report.CompareRows(dynamics, found.dynamics, expected.dynamics);
    report.CompareRows(constraints, found.constraints, expected.constraints);
  }

  Index first = 0;
  for (const ResidualGroup& g : structure.residuals) {
    report.CheckLoss(g, own.residuals().segment(first, g.size).squaredNorm());
    first += g.size;
  }

  // Compares what add(evaluator, hessian) adds for the stage's own second
  // derivatives with what it adds for differences.
  const auto check = [&](const std::string& name, bool rough, const auto& add) {
    Eigen::MatrixXd hessians[2];
    StageEvaluator* evaluators[2] = {&own, &second};
    for (int e = 0; e < 2; ++e) {
      StageEvaluator& evaluator = *evaluators[e];
      evaluator.ForgetPoint();
      evaluator.MoveTo(xu, p);
      evaluator.PrepareHessian(s.num_dynamics > 0 ? evaluator.NextState()
                                                  : Eigen::VectorXd());
      hessians[e] = Eigen::MatrixXd::Zero(n, n);
      add(evaluator, hessians[e]);
    }
    report.CompareHessians(name, hessians[0], hessians[1], rough);
  };
  // One group without a Jacobian makes the differences coarser for all of them.
  const auto is_rough = [](const auto& groups, DerivativeSource source) {
    return std::any_of(groups.begin(), groups.end(), [&](const auto& g) {
      return g.jacobian.value_or(source) == kDifference;
    });
  };
  if (own.supplies_residual_hessian()) {
    const bool rough =
        is_rough(structure.residuals, structure.residual_jacobian);
    Index row = 0;
    for (const ResidualGroup& g : structure.residuals) {
      Eigen::VectorXd used = Eigen::VectorXd::Zero(s.num_residuals);
      used.segment(row, g.size) = SomeWeights(g.size);
      row += g.size;
      check(absl::StrCat("residual ", g.name), rough,
            [&](StageEvaluator& e, Eigen::MatrixXd& hessian) {
              e.AddResidualHessian(used.data(), hessian);
            });
    }
  }
  if (structure.cost_hessian.has_value()) {
    check("cost", structure.cost_gradient == kDifference,
          [](StageEvaluator& e, Eigen::MatrixXd& hessian) {
            e.LagrangianHessian(1.0, nullptr, nullptr, hessian);
          });
  }
  if (structure.dynamics_hessian.has_value() && s.num_dynamics > 0) {
    const Eigen::VectorXd weights = SomeWeights(s.num_dynamics);
    check("dynamics", structure.dynamics_jacobian == kDifference,
          [&](StageEvaluator& e, Eigen::MatrixXd& hessian) {
            e.LagrangianHessian(0.0, weights.data(), nullptr, hessian);
          });
  }
  if (structure.constraint_hessian.has_value()) {
    const bool rough =
        is_rough(structure.constraints, structure.constraint_jacobian);
    const Eigen::VectorXd weights = SomeWeights(s.num_constraints);
    Index row = 0;
    for (const ConstraintGroup& g : structure.constraints) {
      const Index size = g.lower.size();
      Eigen::VectorXd used = Eigen::VectorXd::Zero(s.num_constraints);
      used.segment(row, size) = weights.segment(row, size);
      row += size;
      check(absl::StrCat("constraint ", g.name), rough,
            [&](StageEvaluator& e, Eigen::MatrixXd& hessian) {
              e.LagrangianHessian(0.0, nullptr, used.data(), hessian);
            });
    }
  }
  errors->insert(errors->end(), report.errors().begin(), report.errors().end());
}

}  // namespace

std::string ToString(const DerivativeError& error) {
  std::string text;
  if (error.stage >= 0) absl::StrAppend(&text, "stage ", error.stage, ", ");
  absl::StrAppend(&text, error.function);
  if (error.function != "objective" && error.function != "cost") {
    absl::StrAppend(&text, ", row ", error.row);
  }
  absl::StrAppend(&text, ", d/d ", error.variable, ": ", error.analytic,
                  ", but finite differences give ", error.numeric);
  return text;
}

std::string ToString(const std::vector<DerivativeError>& errors) {
  std::string text;
  for (const DerivativeError& error : errors) {
    absl::StrAppend(&text, ToString(error), "\n");
  }
  return text;
}

absl::StatusOr<std::vector<DerivativeError>> CheckDerivatives(
    Nlp& problem, const ConstVectorRef& x, double tolerance) {
  NlpChecker checker(problem);
  if (absl::Status status = checker.Setup(); !status.ok()) return status;
  if (absl::Status status = checker.CheckPoint(x); !status.ok()) return status;
  const NlpStructure& structure = problem.structure();
  const ProblemInfo& info = checker.info();
  std::vector<std::string> variables(info.num_steps);
  for (Index j = 0; j < info.num_steps; ++j) {
    const Index i = info.point_of_step[j];
    variables[j] =
        i >= 0 ? absl::StrCat("x[", i, "]") : absl::StrCat("step ", j, " of x");
  }
  Report report(tolerance, -1, std::move(variables));

  const Eigen::VectorXd point = x;
  const Eigen::MatrixXd numeric = checker.Numeric(point);
  if (!numeric.allFinite()) {
    return absl::InvalidArgumentError(
        "The problem is undefined at the point or next to it");
  }
  const Index r = checker.num_residuals();
  const Eigen::VectorXd other = Detour(checker.space(), point);
  const std::vector<NamedRows> objective = {
      {"objective", 1, structure.gradient != kDifference}};
  NlpMatrices found = checker.MakeMatrices();
  for (bool again : {false, true}) {
    if (again) checker.CallAnalytic(other, &found);
    const Eigen::MatrixXd analytic = checker.Analytic(point, &found);
    report.CompareRows(objective, analytic.topRows(1), numeric.topRows(1));
    report.CompareRows(checker.Residuals(), analytic.middleRows(1, r),
                       numeric.middleRows(1, r));
    report.CompareRows(checker.Constraints(),
                       analytic.bottomRows(info.num_rows),
                       numeric.bottomRows(info.num_rows));
  }
  Index first = 0;
  const std::vector<NamedRows> residuals = checker.Residuals();
  const Eigen::VectorXd values = checker.Values(point).segment(1, r);
  for (size_t g = 0; g < residuals.size(); ++g) {
    const ResidualGroup& group = structure.residuals[g];
    report.CheckLoss(group, values.segment(first, group.size).squaredNorm());
    const std::optional<DerivativeSource> source =
        group.hessian.has_value() ? group.hessian : structure.residual_hessian;
    if (source == DerivativeSource::kAnalytic) {
      CheckResidualHessian(checker, point, residuals[g], first, &report);
    }
    first += group.size;
  }
  if (!structure.hessian.has_value()) return std::move(report.errors());

  // The user's object has moved without the evaluator knowing.
  checker.evaluator().StartSolve();
  // All at once first. The parts are only needed to name what is wrong.
  const Eigen::VectorXd weights = SomeWeights(info.num_rows);
  const bool rough_objective = structure.gradient == kDifference;
  const std::vector<NamedRows> constraints = checker.Constraints();
  const bool rough =
      rough_objective ||
      std::any_of(constraints.begin(), constraints.end(),
                  [](const NamedRows& g) { return !g.analytic; });
  const size_t before = report.size();
  if (CheckNlpHessian(checker, point, "Lagrangian", 1.0, weights, rough,
                      &report)) {
    return std::move(report.errors());
  }
  const std::vector<DerivativeError> whole(report.errors().begin() + before,
                                           report.errors().end());
  report.Drop(before);
  CheckNlpHessian(checker, point, "objective", 1.0,
                  Eigen::VectorXd::Zero(info.num_rows), rough_objective,
                  &report);
  Index row = 0;
  for (const NamedRows& group : constraints) {
    Eigen::VectorXd used = Eigen::VectorXd::Zero(info.num_rows);
    used.segment(row, group.size) = weights.segment(row, group.size);
    row += group.size;
    CheckNlpHessian(checker, point, group.name, 0.0, used, !group.analytic,
                    &report);
  }
  if (report.size() == before) {
    report.errors().insert(report.errors().end(), whole.begin(), whole.end());
  }
  return std::move(report.errors());
}

absl::StatusOr<std::vector<DerivativeError>> CheckDerivatives(
    OcpProblem& problem, const Trajectory& at, double tolerance) {
  if (absl::Status status = problem.Validate(); !status.ok()) return status;
  const Eigen::VectorXd& x = at.x;
  const OcpOffsets offsets(problem.layout());
  if (x.size() != problem.MakeTrajectory().x.size() ||
      at.num_stages() != problem.num_stages()) {
    return absl::InvalidArgumentError(
        "The trajectory does not fit the problem; get one from "
        "OcpProblem::MakeTrajectory");
  }
  std::vector<DerivativeError> errors;
  Index point = 0;
  for (Index k = 0; k < problem.num_stages(); ++k) {
    const Index size = at.state(k).size() + at.control(k).size();
    CheckStage(problem.stage(k), k, offsets.stages[k],
               problem.parameter_bounds(), x.segment(point, size),
               x.tail(offsets.num_parameters), tolerance, &errors);
    point += size;
  }
  return errors;
}

namespace {

// First derivatives and their errors, one row per function.
struct Slopes {
  Eigen::MatrixXd values;
  Eigen::MatrixXd noise;
  ProbeSteps steps;  // For the rows that are differences.
};

// What is undefined counts as not zero.
bool IsNonzero(double value, double noise) {
  return !(std::abs(value) <= noise);
}

}  // namespace

absl::StatusOr<SparseLayout> DetectSparsity(Nlp& problem,
                                            const ConstVectorRef& x0) {
  if (!std::holds_alternative<DenseLayout>(problem.structure().layout)) {
    return absl::InvalidArgumentError(
        "DetectSparsity needs a problem with a DenseLayout");
  }
  NlpChecker checker(problem);
  if (absl::Status status = checker.Setup(); !status.ok()) return status;
  if (absl::Status status = checker.CheckPoint(x0); !status.ok()) return status;
  const ProblemInfo& info = checker.info();
  const Index n = info.num_steps;
  const Index num_rows = info.num_rows;
  // Rows: the objective, residuals, constraints.
  Eigen::MatrixXd jacobian =
      Eigen::MatrixXd::Zero(1 + checker.num_residuals() + num_rows, n);
  Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(n, n);

  const NlpStructure& s = problem.structure();
  bool exact = s.hessian.has_value() && *s.hessian != kDifference &&
               s.objective_hessian != kDifference;
  for (const ConstraintGroup& group : s.constraints) {
    exact = exact && group.hessian != kDifference;
  }
  std::vector<bool> is_analytic = {s.gradient != kDifference};
  for (const auto& groups : {checker.Residuals(), checker.Constraints()}) {
    for (const NamedRows& group : groups) {
      is_analytic.insert(is_analytic.end(), group.size, group.analytic);
    }
  }
  // Of the rows in the Lagrangian. Residuals are not part of its Hessian.
  Eigen::VectorXd weights = Eigen::VectorXd::Zero(jacobian.rows());
  weights[0] = 1.0;
  weights.tail(num_rows) = SomeWeights(num_rows);

  // Rows of the Lagrangian without first derivatives of their own, and the
  // weights of those that have them.
  std::vector<Index> numeric_rows;
  Eigen::VectorXd analytic_weights = weights;
  for (Index i = 0; i < jacobian.rows(); ++i) {
    if (!is_analytic[i] && weights[i] != 0.0) {
      numeric_rows.push_back(i);
      analytic_weights[i] = 0.0;
    }
  }
  ProbeSpace& space = checker.space();
  const auto values_at = [&](const Eigen::VectorXd& z) {
    return checker.Values(z);
  };

  // First derivatives of all rows. Those the problem does not write are
  // differences over long steps. They are not accurate, but show whether a
  // function depends on a variable, which they do best far above the roundoff.
  NlpMatrices matrices = checker.MakeMatrices();
  const auto find_slopes = [&](const Eigen::VectorXd& x) {
    Slopes slopes;
    slopes.values = checker.Analytic(x, &matrices);
    slopes.noise = Eigen::MatrixXd::Zero(jacobian.rows(), n);
    if (absl::c_all_of(is_analytic, [](bool b) { return b; })) return slopes;
    const Eigen::MatrixXd differences =
        Differences(space, x, kDetour, kDetour, values_at, &slopes.steps);
    const Eigen::VectorXd lengths = slopes.steps.plus + slopes.steps.minus;
    const Eigen::VectorXd values = checker.Values(x).cwiseAbs();
    for (Index i = 0; i < jacobian.rows(); ++i) {
      if (is_analytic[i]) continue;
      slopes.values.row(i) = differences.row(i);
      slopes.noise.row(i) =
          kRoundoff * values[i] * lengths.cwiseInverse().transpose();
    }
    return slopes;
  };
  // The lower triangle of the Lagrangian's Hessian in the same way, with zeros
  // for what may be roundoff. First the rows with analytic first derivatives.
  const auto add_differences_of_slopes = [&](const Eigen::VectorXd& x,
                                             const Slopes& slopes,
                                             Eigen::MatrixXd* h) {
    ProbeSteps steps;
    const Eigen::MatrixXd differences = Differences(
        space, x, kDetour, kDetour,
        [&](const Eigen::VectorXd& z) -> Eigen::VectorXd {
          return checker.Analytic(z, &matrices).transpose() * analytic_weights;
        },
        &steps);
    const Eigen::VectorXd noise = 2.0 * kRoundoff *
                                  slopes.values.cwiseAbs().transpose() *
                                  analytic_weights.cwiseAbs();
    for (Index j = 0; j < n; ++j) {
      const double length = steps.plus[j] + steps.minus[j];
      for (Index i = 0; i < n; ++i) {
        if (IsNonzero(differences(i, j), noise[i] / length)) {
          (*h)(std::max(i, j), std::min(i, j)) = 1.0;
        }
      }
    }
  };
  // Then the others, from second differences of their values.
  const auto add_second_differences = [&](const Eigen::VectorXd& x,
                                          const Slopes& slopes,
                                          Eigen::MatrixXd* h) {
    // One step for each coordinate, in a direction where values are defined.
    const Eigen::VectorXd steps =
        (slopes.steps.plus.array() > 0.0)
            .select(slopes.steps.plus, -slopes.steps.minus);
    Eigen::VectorXd point = x;
    Eigen::VectorXd dx = Eigen::VectorXd::Zero(n);
    const auto moved = [&](absl::Span<const Index> cols, double fraction) {
      space.Move(x, cols, fraction, steps, dx, point);
      const Eigen::VectorXd values = checker.Values(point);
      space.Restore(x, cols, point);
      return values;
    };
    // Whether a - b - c + d is not zero in some row.
    const auto differ = [&](const Eigen::VectorXd& a, const Eigen::VectorXd& b,
                            const Eigen::VectorXd& c, const Eigen::VectorXd& d,
                            const Eigen::VectorXd& noise) {
      return absl::c_any_of(numeric_rows, [&](Index i) {
        const double size =
            std::abs(a[i]) + std::abs(b[i]) + std::abs(c[i]) + std::abs(d[i]);
        return IsNonzero((a[i] - b[i]) - (c[i] - d[i]),
                         kRoundoff * size + noise[i]);
      });
    };
    const Eigen::VectorXd here = checker.Values(x);
    const Eigen::VectorXd none = Eigen::VectorXd::Zero(here.size());
    std::vector<Eigen::VectorXd> ends(n);
    for (Index j = 0; j < n; ++j) ends[j] = moved({j}, 1.0);
    for (Index j = 0; j < n; ++j) {
      // The middle of the step is rounded.
      const Index p = info.point_of_step[j];
      const Eigen::VectorXd noise = kRoundoff * (p < 0 ? 0.0 : std::abs(x[p])) *
                                    slopes.values.col(j).cwiseAbs();
      const Eigen::VectorXd middle = moved({j}, 0.5);
      if (differ(ends[j], middle, middle, here, noise)) (*h)(j, j) = 1.0;
      for (Index i = j + 1; i < n; ++i) {
        if (differ(moved({i, j}, 1.0), ends[i], ends[j], here, none)) {
          (*h)(i, j) = 1.0;
        }
      }
    }
  };

  std::mt19937 random(1);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  int num_points = 0;
  for (int trial = 0; trial < 10 && num_points < 3; ++trial) {
    // The first few points are far apart, and later ones closer to x0.
    const double size = 0.1 * std::pow(0.3, trial / 3);
    Eigen::VectorXd dx(n);
    for (Index j = 0; j < n; ++j) {
      const Index i = info.point_of_step[j];
      const double x = i < 0 ? 0.0 : x0[i];
      dx[j] = size * std::max(1.0, std::abs(x)) * uniform(random);
      if (i >= 0) {
        dx[j] = std::clamp(x + dx[j], info.lower[j], info.upper[j]) - x;
      }
    }
    Eigen::VectorXd x = x0;
    checker.evaluator().Integrate(x0, dx, x);
    if (!checker.Values(x).allFinite()) continue;
    const Slopes slopes = find_slopes(x);
    Eigen::MatrixXd h = Eigen::MatrixXd::Zero(n, n);
    if (exact) {
      checker.evaluator().StartSolve();
      if (!checker.evaluator().EvaluateDerivatives(x) ||
          !checker.evaluator().EvaluateHessian({}, weights.tail(num_rows))) {
        continue;
      }
      h = checker.evaluator().hessian().ToDense();
    } else {
      if (!analytic_weights.isZero(0.0))
        add_differences_of_slopes(x, slopes, &h);
      if (!numeric_rows.empty()) add_second_differences(x, slopes, &h);
    }
    ++num_points;
    for (Index j = 0; j < n; ++j) {
      // At the one value of a fixed variable, an entry can be zero that is not
      // when the bounds change.
      for (Index i = 0; i < slopes.values.rows(); ++i) {
        if (IsNonzero(slopes.values(i, j), slopes.noise(i, j)) ||
            (!is_analytic[i] && info.fixed[j])) {
          jacobian(i, j) = 1.0;
        }
      }
      for (Index i = j; i < n; ++i) {
        if (h(i, j) != 0.0 || (!exact && (info.fixed[i] || info.fixed[j]))) {
          hessian(i, j) = 1.0;
        }
      }
    }
  }
  if (num_points == 0) {
    return absl::InvalidArgumentError(
        "The problem is undefined at every point that was tried around x0");
  }
  const auto pattern = [](const Eigen::MatrixXd& m) {
    SparsityPattern result;
    for (Index j = 0; j < m.cols(); ++j) {
      for (Index i = 0; i < m.rows(); ++i) {
        if (m(i, j) != 0.0) result.nonzeros.emplace_back(i, j);
      }
    }
    return result;
  };
  // Any two variables of a residual may have a second derivative. Looking for
  // exact zeros would save little: the solver stores these entries anyway.
  const Eigen::MatrixXd residuals =
      jacobian.middleRows(1, checker.num_residuals());
  Eigen::MatrixXd residual_hessian = Eigen::MatrixXd::Zero(n, n);
  Index row = 0;
  for (const ResidualGroup& group : s.residuals) {
    if (group.hessian.has_value() || s.residual_hessian.has_value()) {
      const auto rows = residuals.middleRows(row, group.size);
      residual_hessian +=
          (rows.transpose() * rows).triangularView<Eigen::Lower>();
    }
    row += group.size;
  }
  return SparseLayout{.jacobian = pattern(jacobian.bottomRows(num_rows)),
                      .residual_jacobian = pattern(residuals),
                      .hessian = pattern(hessian),
                      .residual_hessian = pattern(residual_hessian)};
}

}  // namespace slop
