#include "talweg/problem/check_derivatives.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "talweg/core/stored_matrix.h"
#include "talweg/problem/evaluator.h"
#include "talweg/problem/finite_difference.h"
#include "talweg/problem/nlp_view.h"
#include "talweg/problem/stage_evaluator.h"

namespace talweg {
namespace {

constexpr DerivativeSource kDifference = DerivativeSource::kFiniteDifference;
constexpr double kRoughTolerance = 1e-3;
// Moves away from the point and back, to find entries that are not rewritten.
constexpr double kDetour = 1e-2;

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

  void Drop(size_t size) { errors_.resize(size); }
  size_t size() const { return errors_.size(); }
  std::vector<DerivativeError>& errors() { return errors_; }

 private:
  void Compare(const std::string& name, Index row, Index col, double analytic,
               double numeric, double tolerance) {
    const double size = std::max({1.0, std::abs(analytic), std::abs(numeric)});
    if (std::abs(analytic - numeric) <= tolerance * size) return;
    // The same entry can be wrong on both visits to the point.
    for (const DerivativeError& e : errors_) {
      if (e.row == row && e.col == col && e.function == name) return;
    }
    errors_.push_back(
        {name, stage_, row, col, variables_[col], analytic, numeric});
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
  const ProbeSpace& space() const { return space_; }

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

  // Rows: the objective, residuals, constraints.
  Eigen::MatrixXd Numeric(const Eigen::VectorXd& x) {
    const Index n = info().num_steps;
    const auto evaluate = [&](const Eigen::VectorXd& z) {
      Eigen::VectorXd values =
          Eigen::VectorXd::Zero(1 + num_residuals_ + info().num_rows);
      problem_.NewPoint(z);
      values[0] = problem_.Objective(z, nullptr);
      if (num_residuals_ > 0) {
        problem_.Residuals(z, values.segment(1, num_residuals_), nullptr);
      }
      if (info().num_rows > 0) {
        problem_.Constraints(z, values.tail(info().num_rows), nullptr);
      }
      return values;
    };
    ProbeSteps steps{Eigen::VectorXd::Zero(n), Eigen::VectorXd::Zero(n)};
    space_.ChooseSteps(x, kCentralStep, kOneSidedStep, &steps);
    Eigen::MatrixXd result =
        Eigen::MatrixXd::Zero(1 + num_residuals_ + info().num_rows, n);
    Eigen::VectorXd dx = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd point = x;
    for (Index j = 0; j < n; ++j) {
      const double step = steps.plus[j] + steps.minus[j];
      if (step == 0.0) continue;
      const absl::Span<const Index> column(&j, 1);
      space_.Move(x, column, 1.0, steps.plus, dx, point);
      const Eigen::VectorXd plus = evaluate(point);
      space_.Move(x, column, -1.0, steps.minus, dx, point);
      result.col(j) = (plus - evaluate(point)) / step;
      space_.Restore(x, column, point);
    }
    return result;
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
bool CompareWithGradient(const NlpChecker& checker, const Eigen::VectorXd& x,
                         const std::string& name,
                         const Eigen::MatrixXd& analytic, bool rough,
                         const Gradient& gradient, Report* report) {
  const Index n = checker.info().num_steps;
  ProbeSteps steps{Eigen::VectorXd::Zero(n), Eigen::VectorXd::Zero(n)};
  if (rough) {
    checker.space().ChooseSteps(x, kNestedStep, kNestedStep, &steps);
  } else {
    checker.space().ChooseSteps(x, kCentralStep, kOneSidedStep, &steps);
  }
  Eigen::MatrixXd numeric = Eigen::MatrixXd::Zero(n, n);
  Eigen::VectorXd dx = Eigen::VectorXd::Zero(n);
  Eigen::VectorXd point = x;
  std::vector<bool> fixed(n);
  for (Index j = 0; j < n; ++j) {
    const double step = steps.plus[j] + steps.minus[j];
    fixed[j] = step == 0.0;
    if (fixed[j]) continue;
    const absl::Span<const Index> column(&j, 1);
    checker.space().Move(x, column, 1.0, steps.plus, dx, point);
    const Eigen::VectorXd plus = gradient(point);
    checker.space().Move(x, column, -1.0, steps.minus, dx, point);
    numeric.col(j) = (plus - gradient(point)) / step;
    checker.space().Restore(x, column, point);
  }
  numeric = 0.5 * (numeric + numeric.transpose()).eval();
  for (Index j = 0; j < n; ++j) {
    if (!fixed[j]) continue;  // Nothing to compare with.
    numeric.col(j) = analytic.col(j);
    numeric.row(j) = analytic.row(j);
  }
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
  // Fixed variables have nothing to compare with.
  std::vector<Index> fixed;
  for (Index j = 0; j < n; ++j) {
    if (own.space().lower[j] == own.space().upper[j]) fixed.push_back(j);
  }
  StageMatrices found(s, n);
  for (bool again : {false, true}) {
    if (again) {
      found.Evaluate(own, other.head(xu.size()), other.tail(p.size()));
    }
    found.Evaluate(own, xu, p);
    Eigen::MatrixXd gradient = numeric.cost_gradient().transpose();
    for (Index j : fixed) {
      gradient(0, j) = own.cost_gradient()[j];
      expected.residuals.col(j) = found.residuals.col(j);
      expected.dynamics.col(j) = found.dynamics.col(j);
      expected.constraints.col(j) = found.constraints.col(j);
    }
    report.CompareRows(cost, own.cost_gradient().transpose(), gradient);
    report.CompareRows(residuals, found.residuals, expected.residuals);
    report.CompareRows(dynamics, found.dynamics, expected.dynamics);
    report.CompareRows(constraints, found.constraints, expected.constraints);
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
    for (Index j : fixed) {
      hessians[1].col(j) = hessians[0].col(j);
      hessians[1].row(j) = hessians[0].row(j);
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
  Eigen::MatrixXd numeric = checker.Numeric(point);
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
    checker.CallAnalytic(point, &found);
    Eigen::MatrixXd analytic(numeric.rows(), numeric.cols());
    analytic << found.gradient.transpose(), found.residual_jacobian.ToDense(),
        found.jacobian.ToDense();
    // A fixed variable has nothing to compare with.
    for (Index j = 0; j < info.num_steps; ++j) {
      if (info.fixed[j]) numeric.col(j) = analytic.col(j);
    }
    report.CompareRows(objective, analytic.topRows(1), numeric.topRows(1));
    report.CompareRows(checker.Residuals(), analytic.middleRows(1, r),
                       numeric.middleRows(1, r));
    report.CompareRows(checker.Constraints(),
                       analytic.bottomRows(info.num_rows),
                       numeric.bottomRows(info.num_rows));
  }
  Index first = 0;
  const std::vector<NamedRows> residuals = checker.Residuals();
  for (size_t g = 0; g < residuals.size(); ++g) {
    const ResidualGroup& group = structure.residuals[g];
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
  Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(info.num_rows, n);
  Eigen::MatrixXd residuals = Eigen::MatrixXd::Zero(checker.num_residuals(), n);
  Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(n, n);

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
    const Eigen::MatrixXd numeric = checker.Numeric(x);
    if (!numeric.allFinite()) continue;
    NlpMatrices analytic = checker.MakeMatrices();
    checker.CallAnalytic(x, &analytic);
    checker.evaluator().StartSolve();
    if (!checker.evaluator().EvaluateDerivatives(x) ||
        !checker.evaluator().EvaluateHessian({}, SomeWeights(info.num_rows))) {
      continue;
    }
    ++num_points;
    // Exact zeros count as zeros in what the user writes. Differences have
    // noise.
    const auto merge = [&](const std::vector<NamedRows>& groups,
                           const Eigen::MatrixXd& own,
                           const Eigen::MatrixXd& differences,
                           Eigen::MatrixXd* found) {
      Index first = 0;
      for (const NamedRows& group : groups) {
        for (Index i = first; i < first + group.size; ++i) {
          const double noise =
              1e-7 * std::max(1e-3, differences.row(i).cwiseAbs().maxCoeff());
          for (Index j = 0; j < n; ++j) {
            // Fixed variables cannot be probed.
            const bool nonzero =
                group.analytic
                    ? own(i, j) != 0.0
                    : info.fixed[j] || std::abs(differences(i, j)) > noise;
            if (nonzero) (*found)(i, j) = 1.0;
          }
        }
        first += group.size;
      }
    };
    merge(checker.Constraints(), analytic.jacobian.ToDense(),
          numeric.bottomRows(info.num_rows), &jacobian);
    merge(checker.Residuals(), analytic.residual_jacobian.ToDense(),
          numeric.middleRows(1, checker.num_residuals()), &residuals);
    const Eigen::MatrixXd h = checker.evaluator().hessian().ToDense();
    const NlpStructure& s = problem.structure();
    bool exact = s.hessian.has_value() && *s.hessian != kDifference &&
                 s.objective_hessian != kDifference;
    for (const ConstraintGroup& group : s.constraints) {
      exact = exact && group.hessian != kDifference;
    }
    const double noise =
        exact ? 0.0 : 1e-3 * std::max(1e-3, h.cwiseAbs().maxCoeff());
    for (Index j = 0; j < n; ++j) {
      for (Index i = j; i < n; ++i) {
        const bool unknown = !exact && (info.fixed[i] || info.fixed[j]);
        if (std::abs(h(i, j)) > noise || unknown) {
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
  Eigen::MatrixXd curvature = Eigen::MatrixXd::Zero(n, n);
  Index row = 0;
  for (const ResidualGroup& group : problem.structure().residuals) {
    if (group.hessian.has_value() ||
        problem.structure().residual_hessian.has_value()) {
      const auto rows = residuals.middleRows(row, group.size);
      curvature += (rows.transpose() * rows).triangularView<Eigen::Lower>();
    }
    row += group.size;
  }
  return SparseLayout{.jacobian = pattern(jacobian),
                      .residual_jacobian = pattern(residuals),
                      .hessian = pattern(hessian),
                      .residual_hessian = pattern(curvature)};
}

}  // namespace talweg
