#include "slop/problem/evaluator.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/strings/str_cat.h"

namespace slop {
namespace {

// Empty if there is nothing wrong.
std::string LossProblem(const Loss& loss) {
  if (!(Weight(loss) >= 0.0) || !std::isfinite(Weight(loss))) {
    return absl::StrCat("the weight must be zero or more, not ", Weight(loss));
  }
  return std::visit(
      [](const auto& l) -> std::string {
        if constexpr (requires { l.delta; }) {
          if (!(l.delta > 0.0)) {
            return absl::StrCat("delta must be positive, not ", l.delta);
          }
        } else if constexpr (requires { l.function; }) {
          if (l.function == nullptr) return "the custom loss is null";
        }
        return "";
      },
      loss);
}

double PenaltyWeight(const Penalty& penalty) {
  return std::visit([](const auto& p) { return p.weight; }, penalty);
}

struct Entry {
  Index row;
  Index col;
  double value;
};

// The first entry that is NaN or infinite.
std::optional<Entry> FirstUndefined(const StoredMatrix& matrix) {
  if (matrix.is_dense()) {
    const auto dense = matrix.dense();
    for (Index j = 0; j < dense.cols(); ++j) {
      for (Index i = 0; i < dense.rows(); ++i) {
        if (!std::isfinite(dense(i, j))) return Entry{i, j, dense(i, j)};
      }
    }
    return std::nullopt;
  }
  const SparseIndex& index = matrix.index();
  for (Index j = 0; j < index.cols; ++j) {
    for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
      const double value = matrix.values()[index.position[p]];
      if (!std::isfinite(value)) return Entry{index.row[p], j, value};
    }
  }
  return std::nullopt;
}

bool SamePenalty(const std::optional<Penalty>& a,
                 const std::optional<Penalty>& b) {
  if (!a.has_value() || !b.has_value()) return a.has_value() == b.has_value();
  return a->index() == b->index() && PenaltyWeight(*a) == PenaltyWeight(*b);
}

}  // namespace

bool HaveSameStructure(const ProblemInfo& a, const ProblemInfo& b) {
  const auto* la = std::get_if<OcpLayout>(&a.layout);
  const auto* lb = std::get_if<OcpLayout>(&b.layout);
  // Only control problems are ever compared.
  if (la == nullptr || lb == nullptr) return false;
  const auto same_size = [](const StageSize& s, const StageSize& t) {
    return s.num_states == t.num_states && s.num_controls == t.num_controls &&
           s.num_constraints == t.num_constraints &&
           s.num_residuals == t.num_residuals;
  };
  const auto same_points = [](const StagePoints& s, const StagePoints& t) {
    return s.x == t.x && s.nx == t.nx && s.u == t.u && s.nu == t.nu;
  };
  const auto same_group = [](const RowGroup& g, const RowGroup& h) {
    return g.name == h.name && g.role == h.role && SamePenalty(g.soft, h.soft);
  };
  if (la->num_initial_rows != lb->num_initial_rows ||
      la->num_parameters != lb->num_parameters ||
      !std::equal(la->stages.begin(), la->stages.end(), lb->stages.begin(),
                  lb->stages.end(), same_size) ||
      !std::equal(a.stage_points.begin(), a.stage_points.end(),
                  b.stage_points.begin(), b.stage_points.end(), same_points) ||
      a.point_of_step != b.point_of_step || a.row_group != b.row_group ||
      !std::equal(a.groups.begin(), a.groups.end(), b.groups.begin(),
                  b.groups.end(), same_group)) {
    return false;
  }
  return true;
}

void Evaluator::SetScaling(double objective, const ConstVectorRef& groups) {
  eigen_assert(objective > 0.0 && (groups.array() > 0.0).all());
  eigen_assert(groups.size() == static_cast<Index>(info_.groups.size()));
  info_.objective_scale = objective;
  for (Index i = 0; i < info_.num_rows; ++i) {
    info_.row_scale[i] = groups[info_.row_group[i]];
  }
  ++num_scalings_;
  scales_rows_ = (info_.row_scale.array() != 1.0).any();
  UpdateRowBounds();
}

void Evaluator::SetStepSizes(const ConstVectorRef& sizes) {
  eigen_assert(sizes.size() == info_.num_steps && (sizes.array() > 0.0).all());
  info_.step_size = sizes;
}

void Evaluator::UpdateRowBounds() {
  info_.row_lower = info_.row_scale.cwiseProduct(unscaled_row_lower_);
  info_.row_upper = info_.row_scale.cwiseProduct(unscaled_row_upper_);
}

bool Evaluator::PredictNextState(Index, const ConstVectorRef&, VectorRef) {
  return false;
}

absl::Status Evaluator::SetUpInfo(const NlpStructure& structure) {
  info_.layout = structure.layout;
  if (const auto* layout = std::get_if<OcpLayout>(&structure.layout)) {
    info_.ocp = std::make_shared<OcpOffsets>(*layout);
  }
  if (absl::Status status = SetUpVariables(structure); !status.ok()) {
    return status;
  }
  if (absl::Status status = SetUpRows(structure); !status.ok()) return status;
  Index num_residuals = 0;
  for (const ResidualGroup& group : structure.residuals) {
    if (const std::string problem = LossProblem(group.loss); !problem.empty()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Residual ", group.name, ": ", problem));
    }
    num_residuals += group.size;
  }
  if (info_.ocp != nullptr && info_.ocp->num_residuals != num_residuals) {
    return absl::InvalidArgumentError(
        absl::StrCat("The residual groups have ", num_residuals,
                     " rows, but the layout has ", info_.ocp->num_residuals));
  }
  ReadBounds(structure);
  if (const BoundsMistake bounds = CheckBounds(); !bounds.message.empty()) {
    return absl::InvalidArgumentError(bounds.message);
  }
  return absl::OkStatus();
}

absl::Status Evaluator::SetUpVariables(const NlpStructure& structure) {
  const Index num_points = structure.num_variables;
  const Manifold* manifold = structure.manifold.get();
  if (manifold != nullptr && manifold->point_size() != num_points) {
    return absl::InvalidArgumentError(
        absl::StrCat("There are ", num_points,
                     " variables, but the manifold's points have size ",
                     manifold->point_size()));
  }
  info_.num_points = num_points;
  info_.num_steps = manifold == nullptr ? num_points : manifold->tangent_size();
  if (info_.ocp != nullptr && info_.ocp->num_steps != info_.num_steps) {
    return absl::InvalidArgumentError(
        absl::StrCat("Steps have size ", info_.num_steps,
                     ", but the layout has ", info_.ocp->num_steps));
  }
  for (const Eigen::VectorXd* bound :
       {&structure.x_lower, &structure.x_upper}) {
    if (bound->size() != 0 && bound->size() != num_points) {
      return absl::InvalidArgumentError(
          absl::StrCat("Variable bounds must be empty or have size ",
                       num_points, ", not ", bound->size()));
    }
  }
  info_.point_of_step.assign(info_.num_steps, -1);
  for (Index i = 0; i < num_points; ++i) {
    const std::optional<Index> step =
        manifold == nullptr ? i : manifold->FlatCoordinate(i);
    if (step.has_value()) {
      info_.point_of_step[*step] = i;
      continue;
    }
    if ((structure.x_lower.size() > 0 && structure.x_lower[i] > -kInfinity) ||
        (structure.x_upper.size() > 0 && structure.x_upper[i] < kInfinity)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Variable ", i,
          " is not a flat coordinate, so it cannot have bounds; use a "
          "constraint"));
    }
  }
  info_.fixed.assign(info_.num_steps, 0);
  info_.initial.assign(info_.num_steps, 0);
  // An Nlp does not say which coordinates its initial rows hold, unless there
  // is one for each. OcpEvaluator marks them itself.
  if (info_.ocp != nullptr &&
      info_.ocp->num_initial_rows == info_.ocp->stages[0].nx) {
    std::fill_n(info_.initial.begin(), info_.ocp->num_initial_rows, 1);
  }
  info_.step_size = Eigen::VectorXd::Ones(info_.num_steps);
  return absl::OkStatus();
}

absl::Status Evaluator::SetUpRows(const NlpStructure& structure) {
  std::map<std::pair<RowRole, std::string>, Index> known;
  const auto group_index = [&](const std::string& name, RowRole role,
                               const std::optional<Penalty>& soft) {
    // Groups of an OCP with the same name are one.
    if (info_.ocp != nullptr) {
      const auto [it, is_new] = known.try_emplace(
          {role, name}, static_cast<Index>(info_.groups.size()));
      if (!is_new) return it->second;
    }
    info_.groups.push_back({name, role, soft});
    return static_cast<Index>(info_.groups.size()) - 1;
  };

  std::vector<RowRole> roles;
  if (info_.ocp != nullptr) {
    roles.assign(info_.ocp->num_rows, RowRole::kConstraint);
    std::fill_n(roles.begin(), info_.ocp->num_initial_rows,
                RowRole::kInitialState);
    for (const StageOffsets& s : info_.ocp->stages) {
      std::fill_n(roles.begin() + s.dynamics, s.num_dynamics,
                  RowRole::kDynamics);
    }
  }
  for (const ConstraintGroup& group : structure.constraints) {
    if (group.lower.size() != group.upper.size()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Constraint ", group.name, ": bounds have different sizes"));
    }
    if (group.hessian.has_value() && !structure.hessian.has_value()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Constraint ", group.name,
                       " has a source for its Hessian, but the problem's "
                       "`hessian` is empty"));
    }
    if (group.soft.has_value() && !(PenaltyWeight(*group.soft) > 0.0)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Constraint ", group.name,
                       ": the weight of a soft constraint must be positive"));
    }
    const Index plain =
        info_.ocp == nullptr
            ? group_index(group.name, RowRole::kConstraint, group.soft)
            : -1;
    for (Index i = 0; i < group.lower.size(); ++i) {
      const size_t row = info_.row_group.size();
      if (info_.ocp == nullptr) {
        info_.row_group.push_back(plain);
      } else if (row >= roles.size() || roles[row] == RowRole::kConstraint) {
        info_.row_group.push_back(
            group_index(group.name, RowRole::kConstraint, group.soft));
        if (!SamePenalty(info_.groups[info_.row_group.back()].soft,
                         group.soft)) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Constraint ", group.name,
              " is soft in one stage and hard, or soft with another weight, in "
              "another; give them different names"));
        }
      } else {
        info_.row_group.push_back(
            roles[row] == RowRole::kDynamics
                ? group_index("dynamics", roles[row], {})
                : group_index("initial state", roles[row], {}));
      }
    }
  }
  info_.num_rows = static_cast<Index>(info_.row_group.size());
  if (info_.ocp != nullptr && info_.ocp->num_rows != info_.num_rows) {
    return absl::InvalidArgumentError(
        absl::StrCat("The constraint groups have ", info_.num_rows,
                     " rows, but the layout has ", info_.ocp->num_rows));
  }
  info_.row_type.assign(info_.num_rows, RowType::kFree);
  info_.row_scale = Eigen::VectorXd::Ones(info_.num_rows);
  return absl::OkStatus();
}

void Evaluator::ReadBounds(const NlpStructure& structure) {
  info_.lower.setConstant(info_.num_steps, -kInfinity);
  info_.upper.setConstant(info_.num_steps, kInfinity);
  for (Index j = 0; j < info_.num_steps; ++j) {
    const Index i = info_.point_of_step[j];
    if (i < 0) continue;
    if (structure.x_lower.size() > 0) info_.lower[j] = structure.x_lower[i];
    if (structure.x_upper.size() > 0) info_.upper[j] = structure.x_upper[i];
  }
  unscaled_row_lower_.resize(info_.num_rows);
  unscaled_row_upper_.resize(info_.num_rows);
  Index row = 0;
  for (const ConstraintGroup& group : structure.constraints) {
    unscaled_row_lower_.segment(row, group.lower.size()) = group.lower;
    unscaled_row_upper_.segment(row, group.upper.size()) = group.upper;
    row += group.lower.size();
  }
  UpdateRowBounds();
}

Evaluator::BoundsMistake Evaluator::CheckBounds() const {
  const auto check = [](double lower, double upper) -> std::string {
    if (std::isnan(lower) || std::isnan(upper)) return "a bound is NaN";
    if (lower > upper) {
      return absl::StrCat("the lower bound ", lower,
                          " is above the upper bound ", upper);
    }
    if (lower == kInfinity || upper == -kInfinity) {
      return absl::StrCat("no number lies between the bounds ", lower, " and ",
                          upper);
    }
    return "";
  };
  for (Index j = 0; j < info_.num_steps; ++j) {
    const double lower = info_.lower[j];
    const double upper = info_.upper[j];
    const std::string mistake = check(lower, upper);
    if (mistake.empty()) continue;
    return {absl::StrCat(VariableName(info_, j), ": ", mistake),
            !std::isnan(lower) && !std::isnan(upper)};
  }
  for (Index i = 0; i < info_.num_rows; ++i) {
    const double lower = unscaled_row_lower_[i];
    const double upper = unscaled_row_upper_[i];
    std::string mistake = check(lower, upper);
    const bool is_nan = std::isnan(lower) || std::isnan(upper);
    // A soft row may be violated.
    bool infeasible = !is_nan && !info_.soft(i).has_value();
    if (mistake.empty() && info_.role(i) != RowRole::kConstraint &&
        lower != upper) {
      mistake = "initial and dynamics rows must be equalities";
      infeasible = false;
    }
    if (mistake.empty()) continue;
    return {absl::StrCat(RowName(info_, i), ": ", mistake), infeasible};
  }
  return {};
}

bool Evaluator::UpdateBoundKinds() {
  const auto kind = [](double lower, double upper) {
    return static_cast<unsigned char>((lower > -kInfinity ? 1 : 0) +
                                      (upper < kInfinity ? 2 : 0) +
                                      (lower == upper ? 4 : 0));
  };
  const Index n = info_.num_steps;
  bool changed = bound_kinds_.empty();
  bound_kinds_.resize(n + info_.num_rows);
  for (Index k = 0; k < n + info_.num_rows; ++k) {
    const unsigned char now =
        k < n ? kind(info_.lower[k], info_.upper[k])
              : kind(unscaled_row_lower_[k - n], unscaled_row_upper_[k - n]);
    changed |= now != bound_kinds_[k];
    bound_kinds_[k] = now;
  }
  if (!changed) return false;
  for (Index j = 0; j < n; ++j) {
    info_.fixed[j] = info_.lower[j] == info_.upper[j];
  }
  if (!fix_later_states_ && info_.ocp != nullptr) {
    for (size_t k = 1; k < info_.ocp->stages.size(); ++k) {
      const StageOffsets& s = info_.ocp->stages[k];
      std::fill_n(info_.fixed.begin() + s.x, s.nx, 0);
    }
  }
  for (Index i = 0; i < info_.num_rows; ++i) {
    info_.row_type[i] = unscaled_row_lower_[i] == unscaled_row_upper_[i]
                            ? RowType::kEquality
                        : info_.row_has_lower(i) || info_.row_has_upper(i)
                            ? RowType::kInequality
                            : RowType::kFree;
  }
  MarkFreeRows();
  return true;
}

std::string Evaluator::FindUndefined(const ConstVectorRef& x,
                                     bool with_hessian) {
  if (!x.allFinite()) return "";
  // "residual hand, row 1", with the stage in front.
  const auto residual_name = [this](const ResidualsView& view, Index row) {
    std::string stage;
    if (info_.ocp != nullptr) {
      size_t k = 0;
      while (row >= info_.ocp->stages[k].residuals +
                        info_.ocp->stages[k].num_residuals) {
        ++k;
      }
      stage = absl::StrCat("stage ", k, ", ");
    }
    size_t g = 0;
    while (row >= (*view.groups)[g].size) row -= (*view.groups)[g++].size;
    return absl::StrCat(stage, "residual ", (*view.groups)[g].name, ", row ",
                        row);
  };
  const auto first_undefined = [](const Eigen::VectorXd& v) {
    Index i = 0;
    while (i < v.size() && std::isfinite(v[i])) ++i;
    return i;
  };

  Values values;
  if (!EvaluateValues(x, &values)) {
    const ResidualsView view = ViewResiduals();
    if (const Index i = first_undefined(view.values); i < view.values.size()) {
      return absl::StrCat(residual_name(view, i), " is ", view.values[i]);
    }
    if (const Index i = first_undefined(values.rows); i < info_.num_rows) {
      return absl::StrCat(RowName(info_, i), " is ", values.rows[i]);
    }
    return absl::StrCat(view.stage < 0
                            ? "the objective"
                            : absl::StrCat("stage ", view.stage, ", the cost"),
                        " is ", values.objective);
  }
  if (!EvaluateDerivatives(x)) {
    const ResidualsView view = ViewResiduals();
    if (view.dropped_values) {
      return "a Jacobian has an entry outside of its sparsity pattern, which "
             "CheckDerivatives can name";
    }
    const auto derivative = [this](const std::string& name, Index j,
                                   double value, bool differences) {
      return absl::StrCat("the derivative of ", name, " by ",
                          VariableName(info_, j), " is ", value,
                          differences ? " (from finite differences; Autodiff "
                                        "or analytic derivatives may work)"
                                      : "");
    };
    if (const auto e = FirstUndefined(*view.jacobian); e.has_value()) {
      return derivative(residual_name(view, e->row), e->col, e->value,
                        UsesDifferences(Part::kResidual, e->row));
    }
    if (const auto e = FirstUndefined(derivatives_.jacobian); e.has_value()) {
      return derivative(RowName(info_, e->row), e->col, e->value,
                        UsesDifferences(Part::kRow, e->row));
    }
    if (const Index j = first_undefined(derivatives_.gradient);
        j < info_.num_steps) {
      return derivative("the objective", j, derivatives_.gradient[j],
                        UsesDifferences(Part::kObjective, j));
    }
    return "a derivative is NaN or infinite";
  }
  if (with_hessian &&
      !EvaluateHessian({}, Eigen::VectorXd::Ones(info_.num_rows))) {
    if (const auto e = FirstUndefined(hessian_); e.has_value()) {
      return absl::StrCat("the second derivative of the Lagrangian by ",
                          VariableName(info_, e->row), " and ",
                          VariableName(info_, e->col), " is ", e->value);
    }
  }
  return "";
}

void Evaluator::MarkFreeRows() {
  const Index n = info_.num_steps;
  if (std::find(info_.fixed.begin(), info_.fixed.end(), 1) ==
      info_.fixed.end()) {
    return;
  }
  std::vector<unsigned char> depends(info_.num_rows, 0);
  for (Index j = 0; j < n; ++j) {
    if (info_.fixed[j]) continue;
    if (derivatives_.jacobian.is_dense())
      return;  // Every row may depend on this variable.
    const SparseIndex& index = derivatives_.jacobian.index();
    for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
      depends[index.row[p]] = 1;
    }
  }
  for (Index i = 0; i < info_.num_rows; ++i) {
    if (!depends[i]) info_.row_type[i] = RowType::kFree;
  }
}

}  // namespace slop
