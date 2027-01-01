// Evaluates an Nlp in any layout.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "slop/problem/evaluator.h"
#include "slop/problem/finite_difference.h"
#include "slop/problem/gauss_newton_assembler.h"
#include "slop/problem/loss.h"

namespace slop {
namespace {

// First derivatives as the user's problem gives them, not scaled, and what is
// needed to find them by finite differences.
struct FirstDerivatives {
  // Function values at one point.
  struct Sample {
    double objective = 0.0;
    Eigen::VectorXd residuals;
    Eigen::VectorXd rows;
  };

  Eigen::VectorXd gradient;  // Of the objective, without residuals.
  StoredMatrix* residual_jacobian = nullptr;
  StoredMatrix* jacobian = nullptr;

  Sample base;
  Sample forward;
  Sample backward;
  Eigen::VectorXd point;
  Eigen::VectorXd probe;
  ProbeSteps steps;
};

// Which functions to differentiate, or to probe.
struct Parts {
  bool objective = false;
  bool residuals = false;
  bool rows = false;
};

// Columns to probe together, for some of the functions.
struct ProbePass {
  Parts parts;
  ColumnGroups groups;
};

bool IsFinite(const Parts& parts, const FirstDerivatives& d) {
  return (!parts.objective || d.gradient.allFinite()) &&
         (!parts.residuals || (d.base.residuals.allFinite() &&
                               d.residual_jacobian->values().allFinite())) &&
         (!parts.rows || d.jacobian->values().allFinite());
}

class NlpEvaluator final : public Evaluator {
 public:
  NlpEvaluator(std::unique_ptr<Nlp> problem, const EvaluatorOptions& options)
      : Evaluator(options),
        problem_(std::move(problem)),
        structure_(problem_->structure()),
        ledger_(options.ledger),
        pool_(options.pool),
        central_step_(options.differences == FiniteDifferenceScheme::kCentral
                          ? kCentralStep
                          : 0.0) {}

  absl::Status Setup();

  std::string FindChange() const override;

  void StartSolve() override {
    counts_ = EvaluationCounts();
    has_point_ = false;
    derivatives_.jacobian.values().setZero();
    residual_jacobian_.values().setZero();
    hessian_.values().setZero();
    user_hessian_.values().setZero();
    probe_jacobian_.values().setZero();
    probe_residual_jacobian_.values().setZero();
    residual_curvature_.values().setZero();
    ReadBounds(structure_);
    SetProbeBounds();
    space_.ForgetEdges();
  }

  void SetStepSizes(const ConstVectorRef& sizes) override {
    Evaluator::SetStepSizes(sizes);
    space_.scale = sizes;
  }

  void Integrate(const ConstVectorRef& x, const ConstVectorRef& dx,
                 VectorRef result) const override {
    if (structure_.manifold == nullptr) {
      result = x + dx;
    } else {
      structure_.manifold->Integrate(x, dx, result);
    }
  }

  void Difference(const ConstVectorRef& from, const ConstVectorRef& to,
                  VectorRef dx) const override {
    if (structure_.manifold == nullptr) {
      dx = to - from;
    } else {
      structure_.manifold->Difference(from, to, dx);
    }
  }

  bool EvaluateValues(const ConstVectorRef& x, Values* values) override {
    const TimeLedger::Scope scope(ledger_, TimeCategory::kEvaluation);
    MoveTo(x);
    values->rows.resize(info_.num_rows);
    ++counts_.objective;
    double objective = problem_->Objective(x, nullptr);
    if (residuals_.size() > 0) {
      ++counts_.residuals;
      problem_->Residuals(x, trial_residuals_, nullptr);
      objective += Cost(trial_residuals_);
    }
    if (info_.num_rows > 0) {
      ++counts_.constraints;
      problem_->Constraints(x, values->rows, nullptr);
      values->rows.array() *= info_.row_scale.array();
    }
    values->objective = info_.objective_scale * objective;
    return std::isfinite(values->objective) && values->rows.allFinite();
  }

  bool EvaluateDerivatives(const ConstVectorRef& x) override {
    const TimeLedger::Scope scope(ledger_, TimeCategory::kEvaluation);
    MoveTo(x);
    derivative_point_ = x;
    dropped_values_ = false;
    const Parts parts{.objective = true,
                      .residuals = residuals_.size() > 0,
                      .rows = info_.num_rows > 0};
    ++(gradient_source_ == kAnalytic ? counts_.gradient : counts_.objective);
    if (parts.residuals) {
      ++(calls_residual_jacobian_ ? counts_.residual_jacobian
                                  : counts_.residuals);
    }
    if (parts.rows) {
      ++(calls_jacobian_ ? counts_.jacobian : counts_.constraints);
    }
    Differentiate(parts, first_);
    derivatives_.gradient = first_.gradient;
    if (dropped_values_ || !IsFinite(parts, first_)) return false;
    if (parts.residuals) {
      residuals_ = first_.base.residuals;
      AddResidualGradient();
      derivatives_.gauss_newton_diagonal *= info_.objective_scale;
    }
    derivatives_.gradient *= info_.objective_scale;
    if (parts.rows) ScaleJacobian();
    return derivatives_.gradient.allFinite();
  }

  bool EvaluateHessian(const HessianParts& parts,
                       const ConstVectorRef& weights) override {
    const TimeLedger::Scope scope(ledger_, TimeCategory::kEvaluation);
    const double objective = parts.objective * info_.objective_scale;
    hessian_.values().setZero();
    const bool exact_residuals =
        parts.residuals && supplies_residual_hessian_ && objective != 0.0;
    if (!structure_.hessian.has_value()) {
      row_work_.setZero();
    } else {
      for (Index i = 0; i < info_.num_rows; ++i) {
        const bool used = info_.role(i) == RowRole::kConstraint
                              ? parts.constraints
                              : parts.dynamics;
        row_work_[i] = used ? info_.row_scale[i] * weights[i] : 0.0;
      }
      if (calls_hessian_) {
        // Leave out what is found by finite differences.
        for (Index i = 0; i < info_.num_rows; ++i) {
          analytic_weights_[i] = hessian_probed_[i] ? 0.0 : row_work_[i];
        }
        // Trial points and probes may have moved the user's object.
        MoveTo(derivative_point_);
        ++counts_.hessian;
        // With residuals, sparse storage has more entries than the user's.
        StoredMatrix& target = has_user_hessian_ ? user_hessian_ : hessian_;
        target.values().setZero();
        problem_->LagrangianHessian(derivative_point_,
                                    objective_hessian_probed_ ? 0.0 : objective,
                                    analytic_weights_, target.ref());
        if (has_user_hessian_) {
          hessian_.values().head(target.values().size()) += target.values();
        }
      }
      for (Index i = 0; i < info_.num_rows; ++i) {
        if (!hessian_probed_[i]) row_work_[i] = 0.0;
      }
    }
    has_residual_curvature_ = false;
    if (exact_residuals) AddResidualHessian(objective);
    AddProbedHessian(objective_hessian_probed_ ? objective : 0.0,
                     exact_residuals && probes_residual_hessian_);
    if (residuals_.size() > 0 && objective != 0.0) {
      AddGaussNewton(objective, exact_residuals);
    }
    return hessian_.values().allFinite();
  }

  void StepAccepted(const ConstVectorRef& x) override {
    const TimeLedger::Scope scope(ledger_, TimeCategory::kEvaluation);
    problem_->StepAccepted(x);
  }

  void MoveTo(const ConstVectorRef& x) override {
    eigen_assert(x.size() == info_.num_points);
    if (has_point_ &&
        (x.size() == 0 || std::memcmp(point_.data(), x.data(),
                                      sizeof(double) * x.size()) == 0)) {
      return;
    }
    point_ = x;
    has_point_ = true;
    problem_->NewPoint(x);
  }

  Nlp* nlp() override { return problem_.get(); }

 protected:
  ResidualsView ViewResiduals() const override {
    return {.groups = &structure_.residuals,
            .values = trial_residuals_,
            .jacobian = &residual_jacobian_,
            .dropped_values = dropped_values_};
  }
  bool UsesDifferences(Part part, Index index) const override {
    return part == Part::kObjective
               ? gradient_source_ == DerivativeSource::kFiniteDifference
               : (part == Part::kResidual ? residual_probed_
                                          : row_probed_)[index] != 0;
  }

 private:
  static constexpr DerivativeSource kAnalytic = DerivativeSource::kAnalytic;

  absl::Status CheckPatterns() const;
  void SetUpMatrices();
  absl::Status SetUpResidualHessian();
  void SetUpSources();
  void SetUpWorkspace(FirstDerivatives& d) const;
  void SetProbeBounds() {
    space_.lower = info_.lower;
    space_.upper = info_.upper;
  }

  // Fills in the outputs for `parts` at the current point, which must be where
  // the user's object is. Leaves the object elsewhere if it had to probe.
  void Differentiate(const Parts& parts, FirstDerivatives& d);
  void CallFunctions(const Parts& parts, const Eigen::VectorXd& x,
                     FirstDerivatives::Sample& sample);
  // Adds the second derivatives of objective * f + row_work_' * c, and of
  // probed_weights_' * r if `residuals`.
  void AddProbedHessian(double objective, bool residuals);
  // Adds those that the problem writes itself, and sets probed_weights_.
  void AddResidualHessian(double scale);
  bool is_dense() const {
    return std::holds_alternative<DenseLayout>(structure_.layout);
  }

  // Calls visit(loss, first row, size) for each residual group.
  template <typename F>
  void ForEachGroup(const F& visit) const {
    Index row = 0;
    for (const ResidualGroup& group : structure_.residuals) {
      visit(group.loss, row, group.size);
      row += group.size;
    }
  }

  double Cost(const Eigen::VectorXd& residuals) const {
    double cost = 0.0;
    ForEachGroup([&](const Loss& loss, Index row, Index size) {
      const double s = residuals.segment(row, size).squaredNorm();
      cost += 0.5 * Weight(loss) * EvaluateLoss(loss, s).value;
    });
    return cost;
  }

  void ScaleJacobian() {
    if ((info_.row_scale.array() == 1.0).all()) return;
    if (is_dense()) {
      derivatives_.jacobian.dense().array().colwise() *=
          info_.row_scale.array();
      return;
    }
    const SparseIndex& index = derivatives_.jacobian.index();
    for (Index p = 0; p < index.num_entries(); ++p) {
      derivatives_.jacobian.values()[index.position[p]] *=
          info_.row_scale[index.row[p]];
    }
  }

  // Also sets gauss_newton_diagonal, unscaled.
  void AddResidualGradient();
  // With `exact`, groups that supply second derivatives use their loss as it
  // is.
  void AddGaussNewton(double scale, bool exact);
  std::unique_ptr<Nlp> problem_;
  const NlpStructure& structure_;
  TimeLedger* ledger_;
  ThreadPool* pool_;
  double central_step_;  // 0 for forward differences.

  // Where derivatives come from. "Probed" ones are found by differences.
  DerivativeSource gradient_source_ = kAnalytic;
  std::vector<unsigned char> row_probed_;
  std::vector<unsigned char> residual_probed_;
  std::vector<unsigned char> hessian_probed_;  // By row.
  bool objective_hessian_probed_ = false;
  bool calls_jacobian_ = false;  // Whether any row is analytic.
  bool calls_residual_jacobian_ = false;
  bool calls_hessian_ = false;
  std::vector<std::optional<DerivativeSource>> residual_hessian_;  // By group.
  bool supplies_residual_hessian_ = false;
  bool calls_residual_hessian_ = false;
  bool probes_residual_hessian_ = false;
  std::vector<ProbePass> passes_;
  SymmetricProbes hessian_probes_;
  ProbeSpace space_;
  Eigen::VectorXd probe_dx_;

  // Whether the user wrote outside of a Jacobian's pattern.
  bool dropped_values_ = false;
  FirstDerivatives first_;   // At derivative_point_.
  FirstDerivatives second_;  // At probes for the Hessian.
  StoredMatrix probe_jacobian_;
  StoredMatrix probe_residual_jacobian_;
  Eigen::VectorXd hessian_probe_;
  ProbeSteps hessian_steps_;
  std::vector<unsigned char> hessian_undefined_;  // By step coordinate.
  Eigen::VectorXd probe_steps_;
  Eigen::VectorXd base_product_;
  Eigen::VectorXd product_;

  Eigen::VectorXd point_;  // Where the user's object is.
  bool has_point_ = false;
  Eigen::VectorXd derivative_point_;

  Eigen::VectorXd row_work_;
  Eigen::VectorXd analytic_weights_;
  Eigen::VectorXd residuals_;  // At derivative_point_.
  Eigen::VectorXd trial_residuals_;
  Eigen::VectorXd weighted_residuals_;
  StoredMatrix residual_jacobian_;
  // Only for a sparse layout with residuals.
  StoredMatrix user_hessian_;
  bool has_user_hessian_ = false;
  // What the problem writes for its residuals.
  StoredMatrix residual_curvature_;
  std::vector<Index> curvature_slots_;  // In hessian_. Only if sparse.
  Eigen::VectorXd written_weights_;
  Eigen::VectorXd probed_weights_;

  GaussNewtonAssembler assembler_;          // Not with a dense layout.
  Eigen::VectorXd product_with_residuals_;  // Only with one.
};

absl::Status NlpEvaluator::Setup() {
  if (absl::Status status = problem_->Validate(); !status.ok()) return status;
  if (absl::Status status = SetUpInfo(structure_); !status.ok()) return status;
  if (pool_ != nullptr) problem_->UseThreads(pool_);
  Index num_residuals = 0;
  for (const ResidualGroup& group : structure_.residuals) {
    num_residuals += group.size;
  }
  residuals_ = Eigen::VectorXd::Zero(num_residuals);
  trial_residuals_ = residuals_;
  weighted_residuals_ = residuals_;
  row_work_ = Eigen::VectorXd::Zero(info_.num_rows);
  analytic_weights_ = row_work_;
  point_ = Eigen::VectorXd::Zero(info_.num_points);
  derivative_point_ = point_;
  if (absl::Status status = CheckPatterns(); !status.ok()) return status;
  SetUpMatrices();
  if (absl::Status s = SetUpResidualHessian(); !s.ok()) return s;
  UpdateBoundKinds();
  SetUpSources();
  return absl::OkStatus();
}

std::string NlpEvaluator::FindChange() const {
  const auto same_bounds = [this](const Eigen::VectorXd& bound) {
    return bound.size() == 0 || bound.size() == info_.num_points;
  };
  if (structure_.num_variables != info_.num_points ||
      !same_bounds(structure_.x_lower) || !same_bounds(structure_.x_upper)) {
    return "the number of variables or of their bounds has changed";
  }
  Index num_rows = 0;
  bool fits = true;
  for (const ConstraintGroup& group : structure_.constraints) {
    num_rows += group.lower.size();
    fits &= group.lower.size() == group.upper.size();
  }
  if (!fits || num_rows != info_.num_rows) {
    return "the number of constraints or of their bounds has changed";
  }
  Index num_residuals = 0;
  for (const ResidualGroup& group : structure_.residuals) {
    num_residuals += group.size;
  }
  if (num_residuals != residuals_.size() ||
      structure_.residuals.size() != residual_hessian_.size()) {
    return "the number of residuals has changed";
  }
  if (structure_.layout.index() != info_.layout.index()) {
    return "the layout has changed";
  }
  if (const auto* now = std::get_if<SparseLayout>(&structure_.layout)) {
    const auto& before = std::get<SparseLayout>(info_.layout);
    if (now->jacobian.nonzeros != before.jacobian.nonzeros ||
        now->residual_jacobian.nonzeros != before.residual_jacobian.nonzeros ||
        now->hessian.nonzeros != before.hessian.nonzeros ||
        now->residual_hessian.nonzeros != before.residual_hessian.nonzeros) {
      return "a sparsity pattern has changed";
    }
  }
  return "";
}

absl::Status NlpEvaluator::CheckPatterns() const {
  const auto* layout = std::get_if<SparseLayout>(&structure_.layout);
  if (layout == nullptr) return absl::OkStatus();
  const auto check = [&](const char* name, const SparsityPattern& pattern,
                         Index rows, bool lower) -> absl::Status {
    for (const auto& [row, col] : pattern.nonzeros) {
      if (row < 0 || row >= rows || col < 0 || col >= info_.num_steps) {
        return absl::InvalidArgumentError(absl::StrCat(
            "The pattern of the ", name, " has entry (", row, ", ", col,
            "), but the matrix is ", rows, " x ", info_.num_steps));
      }
      if (lower && row < col) {
        return absl::InvalidArgumentError(absl::StrCat(
            "The pattern of the ", name, " has entry (", row, ", ", col,
            ") above the diagonal; list the lower triangle only"));
      }
    }
    return absl::OkStatus();
  };
  if (absl::Status s =
          check("Jacobian", layout->jacobian, info_.num_rows, false);
      !s.ok()) {
    return s;
  }
  if (absl::Status s = check("residual Jacobian", layout->residual_jacobian,
                             residuals_.size(), false);
      !s.ok()) {
    return s;
  }
  if (absl::Status s = check("residual Hessian", layout->residual_hessian,
                             info_.num_steps, true);
      !s.ok()) {
    return s;
  }
  return check("Hessian", layout->hessian, info_.num_steps, true);
}

absl::Status NlpEvaluator::SetUpResidualHessian() {
  for (const ResidualGroup& group : structure_.residuals) {
    const std::optional<DerivativeSource> source =
        group.hessian.has_value() ? group.hessian : structure_.residual_hessian;
    residual_hessian_.push_back(source);
    if (!source.has_value() || group.size == 0) continue;
    supplies_residual_hessian_ = true;
    (*source == kAnalytic ? calls_residual_hessian_
                          : probes_residual_hessian_) = true;
  }
  if (!supplies_residual_hessian_) return absl::OkStatus();
  written_weights_ = residuals_;
  probed_weights_ = residuals_;
  if (!calls_residual_hessian_) return absl::OkStatus();
  const auto* layout = std::get_if<SparseLayout>(&structure_.layout);
  if (layout == nullptr) {
    residual_curvature_ = hessian_;
    return absl::OkStatus();
  }
  const Index n = info_.num_steps;
  residual_curvature_ = StoredMatrix::Sparse(n, n, layout->residual_hessian,
                                             /*symmetric=*/true);
  for (const auto& [row, col] : layout->residual_hessian.nonzeros) {
    const Index slot = hessian_.index().Find(row, col);
    if (slot < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "The pattern of the residual Hessian has entry (", row, ", ", col,
          "), but no residual depends on both variables"));
    }
    curvature_slots_.push_back(slot);
  }
  return absl::OkStatus();
}

void NlpEvaluator::AddResidualHessian(double scale) {
  size_t g = 0;
  ForEachGroup([&](const Loss& loss, Index row, Index size) {
    const std::optional<DerivativeSource>& source = residual_hessian_[g++];
    const auto r = residuals_.segment(row, size);
    has_residual_curvature_ |=
        source.has_value() &&
        (source != kAnalytic || LeavesOutSecond(loss, r.squaredNorm()));
    const double weight =
        scale * Weight(loss) * EvaluateLoss(loss, r.squaredNorm()).first;
    written_weights_.segment(row, size) =
        (source == kAnalytic ? weight : 0) * r;
    probed_weights_.segment(row, size) =
        (source == DerivativeSource::kFiniteDifference ? weight : 0) * r;
  });
  if (!calls_residual_hessian_) return;
  MoveTo(derivative_point_);
  residual_curvature_.values().setZero();
  if (!calls_hessian_) ++counts_.hessian;
  problem_->ResidualHessian(derivative_point_, written_weights_,
                            residual_curvature_.ref());
  has_residual_curvature_ |= !residual_curvature_.values().isZero(0.0);
  if (curvature_slots_.empty()) {
    if (std::holds_alternative<SparseLayout>(structure_.layout)) return;
    hessian_.values() += residual_curvature_.values();
    return;
  }
  for (size_t e = 0; e < curvature_slots_.size(); ++e) {
    hessian_.values()[curvature_slots_[e]] +=
        residual_curvature_.values()[static_cast<Index>(e)];
  }
}

void NlpEvaluator::SetUpSources() {
  const auto probed = [](DerivativeSource source) {
    return source == DerivativeSource::kFiniteDifference;
  };
  gradient_source_ = structure_.gradient;
  for (const ConstraintGroup& group : structure_.constraints) {
    const bool jacobian = probed(group.jacobian.value_or(structure_.jacobian));
    const bool hessian = structure_.hessian.has_value() &&
                         probed(group.hessian.value_or(*structure_.hessian));
    row_probed_.insert(row_probed_.end(), group.lower.size(), jacobian);
    hessian_probed_.insert(hessian_probed_.end(), group.lower.size(), hessian);
    calls_jacobian_ |= !jacobian && group.lower.size() > 0;
    calls_hessian_ |= structure_.hessian.has_value() && !hessian;
  }
  for (const ResidualGroup& group : structure_.residuals) {
    const bool jacobian =
        probed(group.jacobian.value_or(structure_.residual_jacobian));
    residual_probed_.insert(residual_probed_.end(), group.size, jacobian);
    calls_residual_jacobian_ |= !jacobian && group.size > 0;
  }
  objective_hessian_probed_ =
      structure_.hessian.has_value() &&
      probed(structure_.objective_hessian.value_or(*structure_.hessian));
  calls_hessian_ |=
      structure_.hessian.has_value() && !objective_hessian_probed_;

  const auto any = [](const std::vector<unsigned char>& flags) {
    return std::find(flags.begin(), flags.end(), 1) != flags.end();
  };
  const Index n = info_.num_steps;
  const Parts probe{.objective = probed(gradient_source_),
                    .residuals = any(residual_probed_),
                    .rows = any(row_probed_)};
  if (is_dense()) {
    if (probe.objective || probe.residuals || probe.rows) {
      passes_.push_back({probe, SingleColumns(n)});
    }
  } else {
    if (probe.objective) {
      passes_.push_back({{.objective = true}, SingleColumns(n)});
    }
    if (probe.residuals || probe.rows) {
      passes_.push_back(
          {{.residuals = probe.residuals, .rows = probe.rows},
           ColorColumns(n,
                        {{&derivatives_.jacobian.index(), &row_probed_},
                         {&residual_jacobian_.index(), &residual_probed_}})});
    }
  }

  const Manifold* manifold = structure_.manifold.get();
  space_ = manifold == nullptr ? ProbeSpace(nullptr, info_.num_points)
                               : ProbeSpace(structure_.manifold, 0);
  SetProbeBounds();
  probe_dx_ = Eigen::VectorXd::Zero(n);
  first_.residual_jacobian = &residual_jacobian_;
  first_.jacobian = &derivatives_.jacobian;
  SetUpWorkspace(first_);
  if (!objective_hessian_probed_ && !any(hessian_probed_) &&
      !probes_residual_hessian_) {
    return;
  }

  hessian_probes_ = is_dense() ? DenseSymmetric(n)
                               : ColorSymmetric(hessian_.index(),
                                                manifold != nullptr &&
                                                    !manifold->is_euclidean());
  probe_jacobian_ = derivatives_.jacobian;
  probe_residual_jacobian_ = residual_jacobian_;
  second_.jacobian = &probe_jacobian_;
  second_.residual_jacobian = &probe_residual_jacobian_;
  SetUpWorkspace(second_);
  hessian_probe_ = point_;
  hessian_steps_ = first_.steps;
  hessian_undefined_.assign(n, 0);
  base_product_ = Eigen::VectorXd::Zero(n);
  product_ = base_product_;
  probe_steps_ = base_product_;
}

void NlpEvaluator::SetUpWorkspace(FirstDerivatives& d) const {
  d.gradient = Eigen::VectorXd::Zero(info_.num_steps);
  d.base.residuals = residuals_;
  d.base.rows = row_work_;
  d.forward = d.base;
  d.backward = d.base;
  d.point = point_;
  d.probe = point_;
  d.steps.plus = d.gradient;
  d.steps.minus = d.gradient;
}

void NlpEvaluator::CallFunctions(const Parts& parts, const Eigen::VectorXd& x,
                                 FirstDerivatives::Sample& sample) {
  ++counts_.finite_difference_probes;
  MoveTo(x);
  if (parts.objective) sample.objective = problem_->Objective(x, nullptr);
  if (parts.residuals) problem_->Residuals(x, sample.residuals, nullptr);
  if (parts.rows) problem_->Constraints(x, sample.rows, nullptr);
}

void NlpEvaluator::Differentiate(const Parts& parts, FirstDerivatives& d) {
  d.point = point_;
  if (parts.objective) {
    d.gradient.setZero();
    VectorRef gradient = d.gradient;
    d.base.objective = problem_->Objective(
        d.point, gradient_source_ == kAnalytic ? &gradient : nullptr);
  }
  if (parts.residuals) {
    MatrixRef jacobian = d.residual_jacobian->ref();
    problem_->Residuals(d.point, d.base.residuals,
                        calls_residual_jacobian_ ? &jacobian : nullptr);
    dropped_values_ |= jacobian.dropped_values();
  }
  if (parts.rows) {
    MatrixRef jacobian = d.jacobian->ref();
    problem_->Constraints(d.point, d.base.rows,
                          calls_jacobian_ ? &jacobian : nullptr);
    dropped_values_ |= jacobian.dropped_values();
  }
  if (passes_.empty()) return;

  d.probe = d.point;
  space_.ChooseSteps(d.point, central_step_, kOneSidedStep, &d.steps);
  // Writes the change of each probed row over the step.
  const auto write_column = [&](Index j, double step, StoredMatrix& matrix,
                                const std::vector<unsigned char>& probed,
                                const Eigen::VectorXd& a,
                                const Eigen::VectorXd& b) {
    if (matrix.is_dense()) {
      auto column = matrix.dense().col(j);
      for (Index i = 0; i < column.size(); ++i) {
        if (probed[i]) column[i] = (a[i] - b[i]) / step;
      }
      return;
    }
    const SparseIndex& index = matrix.index();
    for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
      const Index i = index.row[p];
      if (!probed[i]) continue;
      // Entries listed twice are summed, so only the first gets the value.
      const bool repeated = p > index.col_start[j] && index.row[p - 1] == i;
      matrix.values()[index.position[p]] =
          repeated ? 0.0 : (a[i] - b[i]) / step;
    }
  };
  const auto is_column_defined = [](const StoredMatrix& matrix, Index j) {
    if (matrix.is_dense()) return matrix.dense().col(j).allFinite();
    const SparseIndex& index = matrix.index();
    for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
      if (!std::isfinite(matrix.values()[index.position[p]])) return false;
    }
    return true;
  };
  for (const ProbePass& pass : passes_) {
    const Parts probe{.objective = pass.parts.objective && parts.objective,
                      .residuals = pass.parts.residuals && parts.residuals,
                      .rows = pass.parts.rows && parts.rows};
    if (!probe.objective && !probe.residuals && !probe.rows) continue;
    const auto is_sample_defined = [&](const FirstDerivatives::Sample& s) {
      return (!probe.objective || std::isfinite(s.objective)) &&
             (!probe.residuals || s.residuals.allFinite()) &&
             (!probe.rows || s.rows.allFinite());
    };
    // Moves `columns` together, which must not share a row, and fills them in.
    // Returns whether the functions were defined.
    const auto difference = [&](absl::Span<const Index> columns) {
      const FirstDerivatives::Sample* ends[2] = {&d.base, &d.base};
      for (const bool forward : {true, false}) {
        const Eigen::VectorXd& steps = forward ? d.steps.plus : d.steps.minus;
        if (std::all_of(columns.begin(), columns.end(),
                        [&](Index j) { return steps[j] == 0.0; })) {
          continue;
        }
        FirstDerivatives::Sample& sample = forward ? d.forward : d.backward;
        space_.Move(d.point, columns, forward ? 1.0 : -1.0, steps, probe_dx_,
                    d.probe);
        CallFunctions(probe, d.probe, sample);
        ends[forward ? 0 : 1] = &sample;
      }
      space_.Restore(d.point, columns, d.probe);
      const auto& [a, b] = ends;
      for (Index j : columns) {
        const double step = d.steps.plus[j] + d.steps.minus[j];
        if (probe.objective) {
          d.gradient[j] = (a->objective - b->objective) / step;
        }
        if (probe.residuals) {
          write_column(j, step, *d.residual_jacobian, residual_probed_,
                       a->residuals, b->residuals);
        }
        if (probe.rows) {
          write_column(j, step, *d.jacobian, row_probed_, a->rows, b->rows);
        }
      }
      return is_sample_defined(*a) && is_sample_defined(*b);
    };
    const auto is_defined = [&](Index j) {
      return (!probe.objective || std::isfinite(d.gradient[j])) &&
             (!probe.residuals || is_column_defined(*d.residual_jacobian, j)) &&
             (!probe.rows || is_column_defined(*d.jacobian, j));
    };
    for (const std::vector<Index>& group : pass.groups) {
      if (difference(group) || !is_sample_defined(d.base)) continue;
      for (Index j : group) {
        if (is_defined(j)) continue;
        space_.TryEachSide(d.point, j, kOneSidedStep, &d.steps, [&, j = j] {
          difference({&j, 1});
          return is_defined(j);
        });
      }
    }
  }
}

void NlpEvaluator::AddProbedHessian(double objective, bool residuals) {
  const Parts parts{.objective = objective != 0.0,
                    .residuals = residuals,
                    .rows = !(row_work_.array() == 0.0).all()};
  if (!parts.objective && !parts.residuals && !parts.rows) return;
  // The gradient of the weighted sum at the user's object.
  const auto evaluate = [&](Eigen::VectorXd& result) {
    Differentiate(parts, second_);
    result.setZero();
    if (parts.objective) result = objective * second_.gradient;
    if (parts.residuals) {
      probe_residual_jacobian_.TransposeMultiplyAdd(1.0, probed_weights_,
                                                    result);
    }
    if (parts.rows) {
      probe_jacobian_.TransposeMultiplyAdd(1.0, row_work_, result);
    }
  };
  MoveTo(derivative_point_);
  evaluate(base_product_);
  ++counts_.finite_difference_probes;
  // Differences of differences need larger steps.
  const bool nested =
      std::any_of(passes_.begin(), passes_.end(), [&](const ProbePass& pass) {
        return (pass.parts.objective && parts.objective) ||
               (pass.parts.residuals && parts.residuals) ||
               (pass.parts.rows && parts.rows);
      });
  const double size = nested ? kNestedStep : kOneSidedStep;
  space_.ChooseSteps(derivative_point_, 0.0, size, &hessian_steps_);
  hessian_probe_ = derivative_point_;
  // Sets product_ to the gradient after moving `columns` together. Some steps
  // may go forward and others backward.
  const auto move = [&](absl::Span<const Index> columns) {
    probe_steps_.setZero();
    for (Index j : columns) {
      probe_steps_[j] = hessian_steps_.plus[j] - hessian_steps_.minus[j];
    }
    space_.Move(derivative_point_, columns, 1.0, probe_steps_, probe_dx_,
                hessian_probe_);
    MoveTo(hessian_probe_);
    ++counts_.finite_difference_probes;
    evaluate(product_);
    space_.Restore(derivative_point_, columns, hessian_probe_);
  };
  const auto add = [&](const SymmetricProbes::Entry& entry) {
    hessian_.values()[entry.position] +=
        entry.weight * (product_[entry.row] - base_product_[entry.row]) /
        probe_steps_[entry.col];
  };
  for (size_t g = 0; g < hessian_probes_.groups.size(); ++g) {
    const std::vector<Index>& group = hessian_probes_.groups[g];
    const std::vector<SymmetricProbes::Entry>& entries =
        hessian_probes_.entries[g];
    move(group);
    const bool defined = product_.allFinite();
    for (Index j : group) hessian_undefined_[j] = 0;
    if (!defined) {
      for (const SymmetricProbes::Entry& entry : entries) {
        if (!std::isfinite(product_[entry.row])) {
          hessian_undefined_[entry.col] = 1;
        }
      }
    }
    for (const SymmetricProbes::Entry& entry : entries) {
      if (hessian_undefined_[entry.col] == 0) add(entry);
    }
    if (defined) continue;
    for (Index j : group) {
      if (hessian_undefined_[j] == 0) continue;
      space_.TryEachSide(
          derivative_point_, j, size, &hessian_steps_, [&, j = j] {
            move({&j, 1});
            return std::all_of(entries.begin(), entries.end(),
                               [&](const SymmetricProbes::Entry& entry) {
                                 return entry.col != j ||
                                        std::isfinite(product_[entry.row]);
                               });
          });
      for (const SymmetricProbes::Entry& entry : entries) {
        if (entry.col == j) add(entry);
      }
    }
  }
}

void NlpEvaluator::SetUpMatrices() {
  const Index n = info_.num_steps;
  const Index m = info_.num_rows;
  const Index num_residuals = residuals_.size();
  derivatives_.gradient = Eigen::VectorXd::Zero(n);
  derivatives_.gauss_newton_diagonal = Eigen::VectorXd::Zero(n);
  product_with_residuals_ = Eigen::VectorXd::Zero(n);

  if (is_dense()) {
    derivatives_.jacobian = StoredMatrix::Dense(m, n);
    residual_jacobian_ = StoredMatrix::Dense(num_residuals, n);
    hessian_ = StoredMatrix::Dense(n, n, /*symmetric=*/true);
    return;
  }
  if (info_.ocp != nullptr) {
    derivatives_.jacobian = StoredMatrix::OcpJacobian(info_.ocp);
    residual_jacobian_ = StoredMatrix::OcpResidualJacobian(info_.ocp);
    hessian_ = StoredMatrix::OcpHessian(info_.ocp);
  } else {
    const auto& layout = std::get<SparseLayout>(structure_.layout);
    derivatives_.jacobian = StoredMatrix::Sparse(m, n, layout.jacobian);
    residual_jacobian_ =
        StoredMatrix::Sparse(num_residuals, n, layout.residual_jacobian);
    hessian_ = StoredMatrix::Sparse(n, n, layout.hessian, /*symmetric=*/true);
  }
  if (num_residuals == 0) return;

  assembler_.SetUp(&structure_.residuals, residual_jacobian_.index(), n, pool_);
  if (info_.ocp == nullptr) {
    // Append entries for the Gauss-Newton part. Those that the user's Hessian
    // also has are summed by whoever reads it.
    user_hessian_ = std::move(hessian_);
    has_user_hessian_ = true;
    SparsityPattern pattern = std::get<SparseLayout>(structure_.layout).hessian;
    const Index num_user = static_cast<Index>(pattern.nonzeros.size());
    const SparsityPattern added = assembler_.Pattern();
    pattern.nonzeros.insert(pattern.nonzeros.end(), added.nonzeros.begin(),
                            added.nonzeros.end());
    hessian_ = StoredMatrix::Sparse(n, n, pattern, /*symmetric=*/true);
    const StoredMatrix lookup = StoredMatrix::Sparse(n, n, added, true);
    assembler_.Place(lookup.index(), num_user);
  } else {
    assembler_.Place(hessian_.index(), 0);
  }
}

void NlpEvaluator::AddResidualGradient() {
  Eigen::VectorXd& diagonal = derivatives_.gauss_newton_diagonal;
  diagonal.setZero();
  if (!is_dense()) {
    assembler_.AddGradient({residuals_, residual_jacobian_},
                           derivatives_.gradient, diagonal);
    return;
  }
  ForEachGroup([&](const Loss& loss, Index row, Index size) {
    const auto r = residuals_.segment(row, size);
    const double s = r.squaredNorm();
    weighted_residuals_.segment(row, size) =
        Weight(loss) * EvaluateLoss(loss, s).first * r;
    const auto jacobian =
        std::as_const(residual_jacobian_).dense().middleRows(row, size);
    const GaussNewtonWeight weight = EvaluateGaussNewtonWeight(loss, s);
    for (Index j = 0; j < info_.num_steps; ++j) {
      const double product = jacobian.col(j).dot(r);
      diagonal[j] += weight.first * jacobian.col(j).squaredNorm() +
                     weight.second * product * product;
    }
  });
  residual_jacobian_.TransposeMultiplyAdd(1.0, weighted_residuals_,
                                          derivatives_.gradient);
}

void NlpEvaluator::AddGaussNewton(double scale, bool exact) {
  if (is_dense()) {
    size_t g = 0;
    ForEachGroup([&](const Loss& loss, Index row, Index size) {
      const bool exact_loss = exact && residual_hessian_[g++].has_value();
      const auto jacobian =
          std::as_const(residual_jacobian_).dense().middleRows(row, size);
      const auto r = residuals_.segment(row, size);
      const GaussNewtonWeight weight =
          EvaluateGaussNewtonWeight(loss, r.squaredNorm(), exact_loss);
      auto hessian = hessian_.dense();
      hessian.selfadjointView<Eigen::Lower>().rankUpdate(jacobian.transpose(),
                                                         scale * weight.first);
      if (weight.second != 0.0) {
        product_with_residuals_.noalias() = jacobian.transpose() * r;
        hessian.selfadjointView<Eigen::Lower>().rankUpdate(
            product_with_residuals_, scale * weight.second);
      }
    });
    return;
  }
  assembler_.AddMatrix({residuals_, residual_jacobian_}, scale,
                       exact ? &residual_hessian_ : nullptr, hessian_.values());
}

}  // namespace

absl::StatusOr<std::unique_ptr<Evaluator>> MakeEvaluator(
    std::unique_ptr<Nlp> problem, const EvaluatorOptions& options) {
  if (problem == nullptr) {
    return absl::InvalidArgumentError("The problem is null");
  }
  auto evaluator = std::make_unique<NlpEvaluator>(std::move(problem), options);
  if (absl::Status status = evaluator->Setup(); !status.ok()) return status;
  return evaluator;
}

}  // namespace slop
